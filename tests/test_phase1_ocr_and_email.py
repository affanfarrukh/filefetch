"""Phase 1 tests: Offline Multilingual OCR, Outlook .msg/.pst parsing, metadata extraction, and OCR API."""

from __future__ import annotations

import io
import sqlite3
import struct
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

from api.server import create_app
from src.database import IndexDatabase
from src.extractors import extract_file
from src.indexer import refresh_workspace, run_workspace_ocr
from src.metadata_extractor import (
    extract_mentioned_dates,
    extract_passage_entities,
    normalize_email_date,
    summarize_file_metadata,
)
from src.models import ExtractedPassage
from src.ocr import (
    _parse_tesseract_tsv,
    extract_image_with_ocr,
    extract_pdf_with_ocr,
    get_ocr_status,
)
from src.pst_parser import _PST_PERMUTE_ENCODE, extract_msg, extract_pst


# ---------------------------------------------------------------------------
# Helpers to synthesize valid OLE2 .msg and Unicode 64-bit .pst binary files
# ---------------------------------------------------------------------------


def _build_minimal_ole2(streams: dict[str, bytes], storages: list[str] | None = None) -> bytes:
    """Construct a spec-compliant OLE2 Compound Binary File (512-byte sectors) for .msg testing."""
    sector_size = 512
    storages = storages or []

    # Build directory entries: 0 = Root Entry, 1..S = storages, S+1.. = streams
    # Directory entry format: 128 bytes each
    entries: list[dict] = [
        {"name": "Root Entry", "type": 5, "start": -2, "size": 0, "children": []}
    ]

    storage_indices: dict[str, int] = {}
    for st in storages:
        idx = len(entries)
        storage_indices[st] = idx
        entries.append({"name": st, "type": 1, "start": -2, "size": 0, "children": []})
        entries[0]["children"].append(idx)

    # Allocate regular 512-byte sectors + 64-byte mini-sectors (spec-compliant for streams < 4096 bytes)
    stream_sectors: list[bytes] = []
    fat: list[int] = []
    mini_sectors: list[bytes] = []
    mini_fat: list[int] = []

    def alloc_sectors(data: bytes) -> tuple[int, int]:
        if not data:
            return -2, 0
        start_sec = len(stream_sectors)
        num_secs = (len(data) + sector_size - 1) // sector_size
        for i in range(num_secs):
            chunk = data[i * sector_size : (i + 1) * sector_size]
            if len(chunk) < sector_size:
                chunk = chunk + b"\x00" * (sector_size - len(chunk))
            stream_sectors.append(chunk)
            fat.append(start_sec + i + 1 if i + 1 < num_secs else 0xFFFFFFFE)
        return start_sec, len(data)

    def alloc_mini_sectors(data: bytes) -> tuple[int, int]:
        if not data:
            return -2, 0
        start_sec = len(mini_sectors)
        num_secs = (len(data) + 64 - 1) // 64
        for i in range(num_secs):
            chunk = data[i * 64 : (i + 1) * 64]
            if len(chunk) < 64:
                chunk = chunk + b"\x00" * (64 - len(chunk))
            mini_sectors.append(chunk)
            mini_fat.append(start_sec + i + 1 if i + 1 < num_secs else 0xFFFFFFFE)
        return start_sec, len(data)

    for full_name, payload in streams.items():
        if "/" in full_name:
            parent_name, leaf = full_name.split("/", 1)
            parent_idx = storage_indices[parent_name]
        else:
            parent_idx = 0
            leaf = full_name
        if len(payload) < 4096:
            start_sec, size = alloc_mini_sectors(payload)
        else:
            start_sec, size = alloc_sectors(payload)
        idx = len(entries)
        entries.append({"name": leaf, "type": 2, "start": start_sec, "size": size, "children": []})
        entries[parent_idx]["children"].append(idx)

    # Store MiniStream on Root Entry and MiniFAT in regular FAT sectors
    mini_stream_bytes = b"".join(mini_sectors)
    if mini_stream_bytes:
        ms_start, ms_size = alloc_sectors(mini_stream_bytes)
        entries[0]["start"] = ms_start
        entries[0]["size"] = ms_size
        while len(mini_fat) % 128 != 0:
            mini_fat.append(0xFFFFFFFF)
        mfat_bytes = struct.pack(f"<{len(mini_fat)}I", *mini_fat)
        mfat_start, _ = alloc_sectors(mfat_bytes)
        mfat_count = len(mfat_bytes) // sector_size
    else:
        mfat_start = 0xFFFFFFFE
        mfat_count = 0

    # Link siblings as a simple right-skewed chain (valid RB-tree traversal for olefile)
    for e in entries:
        e["left"] = 0xFFFFFFFF
        e["right"] = 0xFFFFFFFF
        e["child"] = 0xFFFFFFFF

    for e in entries:
        kids = e["children"]
        if not kids:
            continue
        e["child"] = kids[0]
        for i in range(len(kids) - 1):
            entries[kids[i]]["right"] = kids[i + 1]

    # Serialize directory entries into 512-byte sectors
    dir_buf = bytearray()
    for e in entries:
        name_utf16 = e["name"].encode("utf-16-le") + b"\x00\x00"
        name_padded = name_utf16.ljust(64, b"\x00")[:64]
        rec = bytearray(128)
        rec[0:64] = name_padded
        struct.pack_into("<H", rec, 64, len(name_utf16))
        rec[66] = e["type"]
        rec[67] = 1  # black node
        struct.pack_into("<III", rec, 68, e["left"], e["right"], e["child"])
        start_val = 0xFFFFFFFE if e["start"] == -2 else e["start"]
        struct.pack_into("<II", rec, 116, start_val, e["size"])
        dir_buf.extend(rec)

    dir_start_sec, _ = alloc_sectors(bytes(dir_buf))

    # Allocate 1 FAT sector
    fat_sec = len(stream_sectors)
    fat.append(0xFFFFFFFD)  # FATSECT
    while len(fat) < 128:
        fat.append(0xFFFFFFFF)  # FREESECT
    fat_bytes = struct.pack("<128I", *fat[:128])
    stream_sectors.append(fat_bytes)

    # Build 512-byte OLE2 header
    hdr = bytearray(512)
    hdr[0:8] = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
    struct.pack_into("<HH", hdr, 24, 0x003E, 0x0003)  # minor, major v3
    struct.pack_into("<H", hdr, 28, 0xFFFE)  # little-endian
    struct.pack_into("<HH", hdr, 30, 9, 6)  # 512-byte sectors, 64-byte mini
    struct.pack_into("<I", hdr, 44, 1)  # 1 FAT sector
    struct.pack_into("<I", hdr, 48, dir_start_sec)
    struct.pack_into("<I", hdr, 56, 4096)  # standard 4096-byte mini stream cutoff
    struct.pack_into("<I", hdr, 60, mfat_start)
    struct.pack_into("<I", hdr, 64, mfat_count)
    struct.pack_into("<I", hdr, 68, 0xFFFFFFFE)  # no DIFAT chain
    struct.pack_into("<I", hdr, 72, 0)
    # DIFAT[0] = fat_sec, rest FREESECT
    difat = [fat_sec] + [0xFFFFFFFF] * 108
    struct.pack_into("<109I", hdr, 76, *difat)

    return bytes(hdr) + b"".join(stream_sectors)


def _datetime_to_filetime(dt: datetime) -> int:
    epoch = datetime(1601, 1, 1, tzinfo=timezone.utc)
    delta = dt.astimezone(timezone.utc) - epoch
    return int(delta.total_seconds() * 10_000_000)


def _build_minimal_unicode_pst(
    *, subject: str, sender: str, recipient: str, body: str, sent_dt: datetime
) -> bytes:
    """Build a valid minimal Unicode 64-bit MS-PST archive with Permutative encryption."""
    # Construct a Property Context (PC) Heap-on-Node (HN) block for one email message.
    # Props stored in BTH:
    #   0x0037 (Subject, 0x001F), 0x0C1A (Sender, 0x001F), 0x0E04 (To, 0x001F),
    #   0x1000 (Body, 0x001F), 0x0039 (ClientSubmitTime, 0x0040)
    def make_hn_alloc_block(props: list[tuple[int, int, bytes]]) -> bytes:
        # Layout inside HN block:
        #   0..11   : HNHDR (ibHnpm[2], bSig=0xEC, bClientSig=0xBC, hidUserRoot[4], rgbFillLevel[4])
        #   12..    : HID items (1-based index in rgibAlloc):
        #             item 1: BTHHEADER (8 bytes) -> hid = 0x20
        #             item 2: BTH leaf records (N * 8 bytes) -> hid = 0x40
        #             items 3..: variable-size property payloads -> hid = 0x60, 0x80, ...
        items: list[bytes] = [b"", b""]  # placeholders for item 1 & item 2
        bth_records = bytearray()

        for prop_id, prop_type, raw_val in props:
            if len(raw_val) <= 4:
                dw = int.from_bytes(raw_val.ljust(4, b"\x00"), "little")
            else:
                item_idx = len(items) + 1  # 1-based HID index
                hid = item_idx << 5
                items.append(raw_val)
                dw = hid
            bth_records.extend(struct.pack("<HHI", prop_id, prop_type, dw))

        bth_header = struct.pack("<BBBB I", 0xB5, 2, 6, 0, 2 << 5)  # hidRoot = item 2 (0x40)
        items[0] = bth_header
        items[1] = bytes(bth_records)

        body_buf = bytearray(12)  # HNHDR placeholder
        offsets: list[int] = []
        for blob in items:
            offsets.append(len(body_buf))
            body_buf.extend(blob)
            while len(body_buf) % 2 != 0:
                body_buf.append(0)
        offsets.append(len(body_buf))  # sentinel end offset

        ib_hnpm = len(body_buf)
        # Fill HNHDR
        struct.pack_into("<HBBII", body_buf, 0, ib_hnpm, 0xEC, 0xBC, 1 << 5, 0)
        # Append HNPAGEMAP: cAlloc (2), cFree (2), rgibAlloc[cAlloc + 1]
        body_buf.extend(struct.pack("<HH", len(items), 0))
        for off in offsets:
            body_buf.extend(struct.pack("<H", off))
        return bytes(body_buf)

    ft_bytes = struct.pack("<Q", _datetime_to_filetime(sent_dt))
    msg_hn = make_hn_alloc_block(
        [
            (0x0037, 0x001F, subject.encode("utf-16-le")),
            (0x0C1A, 0x001F, sender.encode("utf-16-le")),
            (0x0E04, 0x001F, recipient.encode("utf-16-le")),
            (0x1000, 0x001F, body.encode("utf-16-le")),
            (0x0039, 0x0040, ft_bytes),
        ]
    )
    # Apply official MS-PST Permutative encryption (bCryptMethod = 1)
    enc_msg_hn = bytes(_PST_PERMUTE_ENCODE[b] for b in msg_hn)

    # Assemble PST layout:
    #   0x0000 .. 0x0400 : PST Header (1024 bytes)
    #   0x0400 ..        : Encrypted data block (BID = 0x100)
    #   0x1000 .. 0x1200 : BBT leaf page (512 bytes)
    #   0x1200 .. 0x1400 : NBT leaf page (512 bytes)
    buf = bytearray(0x1400)
    buf[0:4] = b"!BDN"
    struct.pack_into("<H", buf, 10, 23)  # wVer = 23 (Unicode 64-bit)
    buf[513] = 1  # bCryptMethod = NDB_CRYPT_PERMUTE

    data_ib = 0x0400
    data_bid = 0x100
    buf[data_ib : data_ib + len(enc_msg_hn)] = enc_msg_hn

    # BBT leaf page at 0x1000 (Unicode: 24-byte entries: bid(8), ib(8), cb(2), cRef(2), pad(4))
    bbt_ib = 0x1000
    struct.pack_into("<QQHH", buf, bbt_ib, data_bid, data_ib, len(enc_msg_hn), 2)
    buf[bbt_ib + 488] = 1  # cEnt
    buf[bbt_ib + 489] = 20  # cEntMax
    buf[bbt_ib + 490] = 24  # cbEnt
    buf[bbt_ib + 491] = 0  # cLevel = 0 (leaf)

    # NBT leaf page at 0x1200 (Unicode: 32-byte entries: nid(8), bidData(8), bidSub(8), nidParent(4), pad(4))
    nbt_ib = 0x1200
    msg_nid = (0x200 << 5) | 0x04  # NID_TYPE_NORMAL_MESSAGE (0x04)
    struct.pack_into("<QQQI", buf, nbt_ib, msg_nid, data_bid, 0, 0x122)
    buf[nbt_ib + 488] = 1  # cEnt
    buf[nbt_ib + 489] = 15  # cEntMax
    buf[nbt_ib + 490] = 32  # cbEnt
    buf[nbt_ib + 491] = 0  # cLevel = 0 (leaf)

    # Root BREF pointers in Unicode header: NBT BREF at 216 (bid, ib), BBT BREF at 232 (bid, ib)
    struct.pack_into("<QQ", buf, 216, 1, nbt_ib)
    struct.pack_into("<QQ", buf, 232, 2, bbt_ib)

    return bytes(buf)


def _create_text_png(path: Path, text: str) -> None:
    """Generate a high-contrast black-on-white PNG containing readable printed text."""
    img = Image.new("RGB", (900, 200), color="white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    draw.text((30, 70), text, fill="black", font=font)
    img.save(path, format="PNG")


def _create_scanned_pdf(path: Path, png_path: Path) -> None:
    """Create an image-only PDF by wrapping a PNG image using Pillow's PDF writer."""
    with Image.open(png_path) as im:
        im.convert("RGB").save(path, format="PDF", resolution=150.0)


# ---------------------------------------------------------------------------
# 1. Metadata, Date & Entity Extraction Tests
# ---------------------------------------------------------------------------


def test_metadata_extractor_dates_entities_and_summary():
    text = (
        "Minutes of Meeting (MOM) signed on 14 March 2023. "
        "Follow-up inspection scheduled for 2023-04-02 under ref DOC-104. "
        "Final approval granted by priya@harbor.local."
    )
    dates = extract_mentioned_dates(text)
    assert "2023-03-14" in dates
    assert "2023-04-02" in dates

    entities = extract_passage_entities(text)
    assert "DOC-104" in entities["reference_codes"]
    assert "priya@harbor.local" in entities["mentioned_emails"]
    assert entities["has_decision_or_action"] is True

    assert normalize_email_date("Wed, 15 Mar 2023 10:30:00 +0000") == "2023-03-15 10:30:00"

    # Keep email timestamp distinct from document body date
    passages = [
        ExtractedPassage(
            location="Email",
            content=text,
            metadata={
                "from": "Priya <priya@harbor.local>",
                "to": "Team <team@harbor.local>",
                "subject": "Approval Confirmation",
                "date": "Wed, 15 Mar 2023 10:30:00 +0000",
                "ocr_used": True,
                "ocr_confidence": 91.5,
            },
        )
    ]
    summary = summarize_file_metadata(passages)
    assert summary["doc_date"] == "2023-04-02" or summary["doc_date"] == "2023-03-14"
    assert summary["email_timestamp"] == "2023-03-15 10:30:00"
    assert summary["email_sender"] == "Priya <priya@harbor.local>"
    assert summary["email_subject"] == "Approval Confirmation"
    assert summary["ocr_used"] is True
    assert summary["ocr_confidence"] == 91.5


# ---------------------------------------------------------------------------
# 2. Outlook .msg and .pst Extractor Tests
# ---------------------------------------------------------------------------


def test_extract_msg_with_headers_body_and_embedded_attachment(tmp_path: Path):
    sent = datetime(2023, 3, 15, 11, 45, 0, tzinfo=timezone.utc)
    ft_bytes = struct.pack("<Q", _datetime_to_filetime(sent))
    # Property stream header (32 bytes) + one 16-byte fixed property entry (tag=0x00390040, flags=6, ft)
    props_stream = b"\x00" * 32 + struct.pack("<IIQ", 0x00390040, 0x00000006, _datetime_to_filetime(sent))

    ole_bytes = _build_minimal_ole2(
        storages=["__attach_version1.0_#00000000"],
        streams={
            "__substg1.0_0037001F": "Project Approval Confirmation".encode("utf-16-le"),
            "__substg1.0_0C1A001F": "Ananya Sharma".encode("utf-16-le"),
            "__substg1.0_0C1F001F": "ananya@harbor.local".encode("utf-16-le"),
            "__substg1.0_0E04001F": "Operations Team".encode("utf-16-le"),
            "__substg1.0_1000001F": "The MOM was officially signed on 14 March 2023.".encode("utf-16-le"),
            "__properties_version1.0": props_stream,
            "__attach_version1.0_#00000000/__substg1.0_3707001F": "Approval_Note.txt".encode("utf-16-le"),
            "__attach_version1.0_#00000000/__substg1.0_37010102": (
                b"Attached budget cap is INR 45,00,000 for Phase 1."
            ),
        },
    )
    msg_path = tmp_path / "approval.msg"
    msg_path.write_bytes(ole_bytes)

    outcome = extract_file(msg_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) >= 2
    combined = "\n".join(p.content for p in outcome.passages)
    assert "Project Approval Confirmation" in combined
    assert "14 March 2023" in combined
    assert "INR 45,00,000" in combined
    assert outcome.passages[0].metadata["subject"] == "Project Approval Confirmation"
    assert "ananya@harbor.local" in (outcome.passages[0].metadata["from"] or "")
    assert "2023-03-15" in (outcome.passages[0].metadata["date"] or "")
    assert any(p.metadata.get("attachment_filename") == "Approval_Note.txt" for p in outcome.passages)


def test_extract_msg_corrupt_fails_gracefully(tmp_path: Path):
    bad = tmp_path / "broken.msg"
    bad.write_bytes(b"not an ole2 msg file at all")
    outcome = extract_msg(bad)
    assert outcome.status == "failed"


def test_extract_pst_pure_python_unicode_permutative_and_corrupt(tmp_path: Path):
    sent = datetime(2023, 6, 10, 9, 15, 0, tzinfo=timezone.utc)
    pst_bytes = _build_minimal_unicode_pst(
        subject="Board Resolution Signed",
        sender="director@harbor.local",
        recipient="finance@harbor.local",
        body="Final board approval confirmed on 10 June 2023 for Tower B.",
        sent_dt=sent,
    )
    pst_path = tmp_path / "archive.pst"
    pst_path.write_bytes(pst_bytes)

    outcome = extract_file(pst_path)
    assert outcome.status == "indexed"
    assert len(outcome.passages) >= 1
    assert "Board Resolution Signed" in outcome.passages[0].content
    assert "Tower B" in outcome.passages[0].content
    assert outcome.passages[0].metadata["from"] == "director@harbor.local"
    assert "2023-06-10" in (outcome.passages[0].metadata["date"] or "")

    bad_pst = tmp_path / "corrupt.pst"
    bad_pst.write_bytes(b"BADHEADER1234567890")
    bad_out = extract_pst(bad_pst)
    assert bad_out.status == "failed"


# ---------------------------------------------------------------------------
# 3. OCR Engine, Image & Scanned PDF Tests
# ---------------------------------------------------------------------------


def test_parse_tesseract_tsv_computes_word_confidence():
    tsv = (
        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
        "5\t1\t1\t1\t1\t1\t10\t10\t50\t20\t96.0\tApproval\n"
        "5\t1\t1\t1\t1\t2\t70\t10\t50\t20\t88.0\tSigned\n"
        "5\t1\t1\t1\t2\t1\t10\t40\t60\t20\t92.0\t2023-03-14\n"
    )
    text, conf = _parse_tesseract_tsv(tsv)
    assert "Approval Signed" in text
    assert "2023-03-14" in text
    assert conf == 92.0


def test_fast_lane_queues_images_as_needs_ocr_and_rejects_corrupt(tmp_path: Path):
    img_path = tmp_path / "scan_receipt.png"
    _create_text_png(img_path, "INVOICE 2023-03-14 APPROVED")

    fast_outcome = extract_file(img_path)
    assert fast_outcome.status == "needs_ocr"

    corrupt_img = tmp_path / "corrupt.jpg"
    corrupt_img.write_bytes(b"\xff\xd8not a real jpeg")
    bad_outcome = extract_file(corrupt_img)
    assert bad_outcome.status == "failed"


def test_extract_image_and_pdf_with_ocr_and_low_confidence_flag(tmp_path: Path, monkeypatch):
    img_path = tmp_path / "doc_photo.png"
    _create_text_png(img_path, "Project Approval Signed 14 March 2023")
    pdf_path = tmp_path / "scanned_mom.pdf"
    _create_scanned_pdf(pdf_path, img_path)

    # Confirm fast-lane flags scanned PDF as needs_ocr
    assert extract_file(pdf_path).status == "needs_ocr"

    # Mock ocr_pil_image to test deterministic high + low confidence tagging
    monkeypatch.setattr(
        "src.ocr.ocr_pil_image",
        lambda _img, languages=None: ("MOM signed on 14 March 2023 — Ref DOC-777", 64.0, "tesseract"),
    )

    img_out = extract_image_with_ocr(img_path, languages=["eng", "hin"])
    assert img_out.status == "indexed"
    assert len(img_out.passages) == 1
    assert img_out.passages[0].metadata["ocr_used"] is True
    assert img_out.passages[0].metadata["ocr_confidence"] == 64.0
    assert img_out.passages[0].metadata["low_ocr_confidence"] is True
    assert "low confidence" in img_out.passages[0].location.lower()

    seen_pages: list[tuple[int, int]] = []
    pdf_out = extract_pdf_with_ocr(
        pdf_path,
        languages=["eng", "hin"],
        on_page=lambda p, n: seen_pages.append((p, n)),
    )
    assert pdf_out.status == "indexed"
    assert seen_pages == [(1, 1)]
    assert "DOC-777" in pdf_out.passages[0].content
    assert pdf_out.passages[0].metadata["ocr_used"] is True


def test_windows_builtin_ocr_live_smoke(tmp_path: Path):
    """Real offline OCR smoke test using Windows built-in WinRT OCR if installed on this PC."""
    status = get_ocr_status()
    if not status["available"]:
        pytest.skip("No local OCR engine available in this environment.")

    img_path = tmp_path / "hello_offline.png"
    _create_text_png(img_path, "HARBOR APPROVAL 2023")
    outcome = extract_image_with_ocr(img_path, languages=["eng"])
    assert outcome.status == "indexed"
    combined = " ".join(p.content for p in outcome.passages).upper()
    assert "HARBOR" in combined or "APPROVAL" in combined or "2023" in combined


# ---------------------------------------------------------------------------
# 4. Database Schema Migration & Resumable OCR Queue + API Tests
# ---------------------------------------------------------------------------


def test_database_auto_migrates_legacy_v13_schema(tmp_path: Path):
    db_path = tmp_path / "legacy_v13.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE workspaces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                folder_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_indexed_at TEXT
            );
            CREATE TABLE files (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                workspace_id INTEGER NOT NULL,
                file_path TEXT NOT NULL,
                relative_path TEXT NOT NULL,
                filename TEXT NOT NULL,
                extension TEXT NOT NULL,
                size_bytes INTEGER NOT NULL,
                mtime_ns INTEGER NOT NULL,
                content_hash TEXT,
                status TEXT NOT NULL,
                status_message TEXT NOT NULL DEFAULT '',
                passage_count INTEGER NOT NULL DEFAULT 0,
                indexed_at TEXT NOT NULL
            );
            INSERT INTO workspaces (name, folder_path, created_at)
            VALUES ('LegacyWS', 'D:/Docs', '2026-01-01T00:00:00+00:00');
            INSERT INTO files (
                workspace_id, file_path, relative_path, filename, extension,
                size_bytes, mtime_ns, content_hash, status, status_message, passage_count, indexed_at
            ) VALUES (
                1, 'D:/Docs/a.txt', 'a.txt', 'a.txt', '.txt', 10, 100, 'abc', 'indexed', 'ok', 1, '2026-01-01T00:00:00+00:00'
            );
            """
        )
    finally:
        conn.close()

    db = IndexDatabase(db_path)
    files = db.list_files(1)
    assert len(files) == 1
    assert files[0].filename == "a.txt"
    assert files[0].ocr_used is False
    assert files[0].doc_date is None


def test_resumable_workspace_ocr_queue_and_cancel_resume(tmp_path: Path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    img1 = docs / "01_notice.png"
    img2 = docs / "02_approval.png"
    _create_text_png(img1, "Notice 2023-03-10")
    _create_text_png(img2, "Approval 2023-03-14")

    db = IndexDatabase(tmp_path / "index.db")
    ws = db.create_workspace("ScanWS", str(docs))
    summary = refresh_workspace(db, ws.id)
    assert summary.needs_ocr == 2
    assert len(db.list_files_needing_ocr(ws.id)) == 2

    cancel_ev = threading.Event()
    calls = 0

    def fake_ocr(_img, languages=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            # Cancel after finishing file #1 so file #2 stays queued!
            cancel_ev.set()
            return ("First scanned notice dated 2023-03-10", 91.0, "tesseract")
        return ("Second approval signed on 14 March 2023", 88.5, "tesseract")

    monkeypatch.setattr("src.ocr.ocr_pil_image", fake_ocr)

    # First run: processes 1 file then pauses
    res1 = run_workspace_ocr(db, ws.id, languages=["eng", "hin"], cancel_event=cancel_ev)
    assert res1["cancelled"] is True
    assert res1["indexed"] == 1
    assert len(db.list_files_needing_ocr(ws.id)) == 1

    # Second run: resumes automatically with only the remaining 1 file
    res2 = run_workspace_ocr(db, ws.id, languages=["eng", "hin"])
    assert res2["cancelled"] is False
    assert res2["total_files"] == 1
    assert res2["indexed"] == 1
    assert len(db.list_files_needing_ocr(ws.id)) == 0

    indexed_files = {f.filename: f for f in db.list_files(ws.id)}
    assert indexed_files["01_notice.png"].ocr_used is True
    assert indexed_files["01_notice.png"].ocr_confidence == 91.0
    assert indexed_files["01_notice.png"].doc_date == "2023-03-10"
    assert indexed_files["02_approval.png"].doc_date == "2023-03-14"


def test_ocr_api_endpoints_isolated(tmp_path: Path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    img = docs / "letter.png"
    _create_text_png(img, "Signed 14 March 2023")

    monkeypatch.setattr(
        "src.ocr.ocr_pil_image",
        lambda _img, languages=None: ("Official letter signed 14 March 2023", 94.0, "tesseract"),
    )

    app = create_app(db_path=tmp_path / "api_test.db")
    client = TestClient(app)

    st = client.get("/api/ocr/status")
    assert st.status_code == 200
    body = st.json()
    assert "language_catalog" in body
    assert any(item["code"] == "hin" for item in body["language_catalog"])

    # Update language selection in isolated test instance (does not mutate user settings.json)
    lang_resp = client.post("/api/ocr/languages", json={"languages": ["eng", "hin", "tam"]})
    assert lang_resp.status_code == 200
    assert lang_resp.json()["selected_languages"] == ["eng", "hin", "tam"]

    # Create workspace -> 1 image flagged needs_ocr -> start background OCR -> verify indexed
    ws_resp = client.post("/api/workspaces", json={"name": "OcrApiWS", "folder_path": str(docs)})
    assert ws_resp.status_code == 200
    ws_id = ws_resp.json()["workspace"]["id"]
    assert ws_resp.json()["workspace"]["counts"]["needs_ocr"] == 1

    start_resp = client.post(f"/api/workspaces/{ws_id}/ocr/start", json={"languages": ["eng", "hin"]})
    assert start_resp.status_code == 200

    # Wait briefly for background OCR thread to finish
    deadline = time.time() + 10.0
    final_status = None
    while time.time() < deadline:
        poll = client.get(f"/api/workspaces/{ws_id}/ocr-status")
        assert poll.status_code == 200
        final_status = poll.json()
        if not final_status["job"]["running"]:
            break
        time.sleep(0.1)

    assert final_status is not None
    assert final_status["job"]["phase"] == "done"
    assert final_status["workspace"]["counts"]["indexed"] == 1
    assert final_status["workspace"]["counts"]["needs_ocr"] == 0
