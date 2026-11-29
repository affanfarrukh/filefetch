"""Pure-Python Microsoft Outlook .msg and .pst extractors with attachment support."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from src.config import IMAGE_EXTENSIONS, SUPPORTED_EXTENSIONS
from src.models import ExtractedPassage, ExtractionOutcome

_FILETIME_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
_MAX_ATTACHMENT_BYTES = 25 * 1024 * 1024  # 25 MB safety cap per embedded email attachment
_MAX_PST_MESSAGES = 25_000  # Safety guard against pathological archives

# Official [MS-PST] §5.1.1 Permutative Decode Table (mpbbR)
_PST_PERMUTE_DECODE = bytes(
    [
        0x36, 0x13, 0x62, 0xA8, 0x21, 0x6E, 0xBB, 0xF4, 0x16, 0xCC, 0x04, 0x7F, 0x64, 0xE8, 0x5D, 0x1E,
        0xF2, 0xCB, 0x2A, 0x74, 0xC5, 0x5E, 0x35, 0xD2, 0x95, 0x47, 0x9E, 0x96, 0x2D, 0x9A, 0x88, 0x4C,
        0x7D, 0x84, 0x3F, 0xDB, 0xAC, 0x31, 0xB6, 0x48, 0x5F, 0xF6, 0xC4, 0xD8, 0x39, 0x8B, 0xE7, 0x23,
        0x3B, 0x38, 0x8E, 0xC8, 0xC1, 0xDF, 0x25, 0xB1, 0x20, 0xA5, 0x46, 0x60, 0x4E, 0x9C, 0xFB, 0xAA,
        0xD3, 0x56, 0x51, 0x45, 0x7C, 0x55, 0x00, 0x07, 0xC9, 0x2B, 0x9D, 0x85, 0x9B, 0x09, 0xA0, 0x8F,
        0xAD, 0xB3, 0x0F, 0x63, 0xAB, 0x89, 0x4B, 0xD7, 0xA7, 0x15, 0x5A, 0x71, 0x66, 0x42, 0xBF, 0x26,
        0x4A, 0x6B, 0x98, 0xFA, 0xEA, 0x77, 0x53, 0xB2, 0x70, 0x05, 0x2C, 0xFD, 0x59, 0x3A, 0x86, 0x7E,
        0xCE, 0x06, 0xEB, 0x82, 0x78, 0x57, 0xC7, 0x8D, 0x43, 0xAF, 0xB4, 0x1C, 0xD4, 0x5B, 0xCD, 0xE2,
        0xE9, 0x27, 0x4F, 0xC3, 0x08, 0x72, 0x80, 0xCF, 0xB0, 0xEF, 0xF5, 0x28, 0x6D, 0xBE, 0x30, 0x4D,
        0x34, 0x92, 0xD5, 0x0E, 0x3C, 0x22, 0x32, 0xE5, 0xE4, 0xF9, 0x9F, 0xC2, 0xD1, 0x0A, 0x81, 0x12,
        0xE1, 0xEE, 0x91, 0x83, 0x76, 0xE3, 0x97, 0xE6, 0x61, 0x8A, 0x17, 0x79, 0xA4, 0xB7, 0xDC, 0x90,
        0x7A, 0x5C, 0x8C, 0x02, 0xA6, 0xCA, 0x69, 0xDE, 0x50, 0x1A, 0x11, 0x93, 0xB9, 0x52, 0x87, 0x58,
        0xFC, 0xED, 0x1D, 0x37, 0x49, 0x1B, 0x6A, 0xE0, 0x29, 0x33, 0x99, 0xBD, 0x6C, 0xD9, 0x94, 0xF3,
        0x40, 0x54, 0x6F, 0xF0, 0xC6, 0x73, 0xB8, 0xD6, 0x3E, 0x65, 0x18, 0x41, 0x1F, 0x2F, 0x5E, 0x03,
        0x0D, 0xB5, 0x67, 0x75, 0x0B, 0x0C, 0x68, 0x64, 0x14, 0xF7, 0x35, 0xD0, 0x7B, 0x2E, 0x3D, 0x44,
        0x10, 0xA3, 0x19, 0x01, 0x70, 0xA2, 0x90, 0xDA, 0x0F, 0xA9, 0x7B, 0xFE, 0xFF, 0x24, 0xA1, 0x10,
    ]
)

# Exact official [MS-PST] §5.1.1 Permutative Encode Table (mpbbS) -> invert cleanly for exact decode table
_PST_PERMUTE_ENCODE = bytes(
    [
        0x47, 0xF1, 0xB4, 0xE6, 0x0B, 0x6A, 0x72, 0x48, 0x85, 0x4E, 0x9E, 0xEB, 0xE2, 0xF8, 0x94, 0x53,
        0xE0, 0xBB, 0xA0, 0x02, 0xE8, 0x5A, 0x09, 0xAB, 0xDB, 0xE3, 0xBA, 0xC6, 0x7C, 0xC3, 0x10, 0xDD,
        0x39, 0x05, 0x96, 0x30, 0xF5, 0x37, 0x60, 0x82, 0x8C, 0xC9, 0x13, 0x4A, 0x6B, 0x1D, 0xF3, 0xFB,
        0x8F, 0x26, 0x97, 0xCA, 0x91, 0x17, 0x01, 0xC4, 0x32, 0x2D, 0x6E, 0x31, 0x95, 0xFF, 0xD9, 0x23,
        0xD1, 0x00, 0x5E, 0x79, 0xDC, 0x44, 0x3B, 0x1A, 0x28, 0xC5, 0x61, 0x57, 0x20, 0x90, 0x3D, 0x83,
        0xB9, 0x43, 0xBE, 0x67, 0xD2, 0x46, 0x42, 0x76, 0xC0, 0x6D, 0x5B, 0x7E, 0xB2, 0x0F, 0x16, 0x29,
        0x3C, 0xA9, 0x03, 0x54, 0x0D, 0xDA, 0x5D, 0xDF, 0xF6, 0xB7, 0xC7, 0x62, 0xCD, 0x8D, 0x06, 0xD3,
        0x69, 0x5C, 0x86, 0xD6, 0x14, 0xF7, 0xA5, 0x66, 0x75, 0xAC, 0xB1, 0xE9, 0x45, 0x21, 0x70, 0x0C,
        0x87, 0x9F, 0x74, 0xA4, 0x22, 0x4C, 0x6F, 0xBF, 0x1F, 0x56, 0xAA, 0x2E, 0xB3, 0x78, 0x33, 0x50,
        0xB0, 0xA3, 0x92, 0xBC, 0xCF, 0x19, 0x1C, 0xA7, 0x63, 0xCB, 0x1E, 0x4D, 0x3E, 0x4B, 0x1B, 0x9B,
        0x4F, 0xE7, 0xF0, 0xEE, 0xAD, 0x3A, 0xB5, 0x59, 0x04, 0xEA, 0x40, 0x55, 0x25, 0x51, 0xE5, 0x7A,
        0x89, 0x38, 0x68, 0x52, 0x7B, 0xFC, 0x27, 0xAE, 0xD7, 0xBD, 0xFA, 0x07, 0xF4, 0xCC, 0x8E, 0x5F,
        0xEF, 0x35, 0x9C, 0x84, 0x2B, 0x15, 0xD5, 0x77, 0x34, 0x49, 0xB6, 0x12, 0x0A, 0x7F, 0x71, 0x88,
        0xFD, 0x9D, 0x18, 0x41, 0x7D, 0x93, 0xD8, 0x58, 0x2C, 0xCE, 0xFE, 0x24, 0xAF, 0xDE, 0xB8, 0x36,
        0xC8, 0xA1, 0x80, 0xA6, 0x99, 0x98, 0xA8, 0x2F, 0x0E, 0x81, 0x65, 0x73, 0xE4, 0xC2, 0xA2, 0x8A,
        0xD4, 0xE1, 0x11, 0xD0, 0x08, 0x8B, 0x2A, 0xF2, 0xED, 0x9A, 0x64, 0x3F, 0xC1, 0x6C, 0xF9, 0xEC,
    ]
)

_PST_PERMUTE_DECODE_EXACT = bytes(
    {v: idx for idx, v in enumerate(_PST_PERMUTE_ENCODE)}[i] for i in range(256)
)


def _filetime_to_iso(ft: int) -> str | None:
    """Convert 64-bit Windows FILETIME (100ns ticks since 1601-01-01) to YYYY-MM-DD HH:MM:SS UTC."""
    if ft <= 0 or ft > 2650467744000000000:  # > year 9999
        return None
    try:
        dt = _FILETIME_EPOCH + timedelta(microseconds=ft // 10)
        if 1970 <= dt.year <= 2100:
            return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        pass
    return None


def _decode_mapi_string(raw: bytes, prop_type: str) -> str:
    if not raw:
        return ""
    if prop_type.upper() == "001F":
        text = raw.decode("utf-16-le", errors="replace")
    else:
        for enc in ("utf-8", "cp1252", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            text = raw.decode("utf-8", errors="replace")
    return text.replace("\x00", "").strip()


def _parse_msg_properties_timestamps(raw: bytes, header_size: int = 32) -> dict[int, int]:
    """Read 64-bit PtypTime (0x0040) properties from a MAPI __properties_version1.0 stream."""
    times: dict[int, int] = {}
    if len(raw) < header_size + 16:
        return times
    pos = header_size
    while pos + 16 <= len(raw):
        prop_type, prop_id, _flags, val = struct.unpack_from("<HHIQ", raw, pos)
        if prop_type == 0x0040:  # PtypTime (FILETIME)
            times[prop_id] = val
        pos += 16
    return times


def _extract_embedded_attachment_passages(
    filename: str,
    payload: bytes,
    email_label: str,
    email_meta: dict[str, Any],
) -> list[ExtractedPassage]:
    """Extract searchable passages from a supported embedded email attachment safely via temp file."""
    from src.extractors import extract_file

    ext = Path(filename).suffix.lower()
    if not ext or ext not in SUPPORTED_EXTENSIONS or ext in IMAGE_EXTENSIONS or ext == ".pst":
        return []
    if not payload or len(payload) > _MAX_ATTACHMENT_BYTES:
        return []

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="filefetch_att_", suffix=ext, delete=False) as tf:
            tf.write(payload)
            tmp_path = Path(tf.name)
        outcome = extract_file(tmp_path)
        if outcome.status != "indexed" or not outcome.passages:
            return []
        passages: list[ExtractedPassage] = []
        for p in outcome.passages[:80]:  # cap giant single attachments
            passages.append(
                ExtractedPassage(
                    location=f'{email_label} · Attachment "{filename}" — {p.location}',
                    content=f'Attachment "{filename}":\n{p.content}',
                    metadata={
                        **email_meta,
                        **p.metadata,
                        "attachment_filename": filename,
                    },
                )
            )
        return passages
    except Exception:
        return []
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def extract_msg(path: Path) -> ExtractionOutcome:
    """Extract headers, timestamps, body (plain or HTML), and attachments from Outlook .msg files."""
    import olefile
    from src.extractors import _chunk_text_segments, _extract_html_text_to_passages, extract_eml

    try:
        head = path.read_bytes()[:256]
    except Exception as exc:
        return ExtractionOutcome(status="failed", passages=[], message=f"Cannot read MSG ({exc})")
    if not head.strip():
        return ExtractionOutcome(status="skipped", message="MSG file is empty.")

    # Handle RFC822 .eml files accidentally saved as .msg
    if not olefile.isOleFile(str(path)):
        low = head.lstrip().lower()
        if any(low.startswith(h) for h in (b"from:", b"date:", b"subject:", b"received:", b"mime-version:")):
            return extract_eml(path)
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message="File is not a valid Outlook (.msg) OLE2 message.",
        )

    ole = None
    try:
        ole = olefile.OleFileIO(str(path))
        streams = ole.listdir(streams=True, storages=False)

        def _read_prop(prop_id_hex: str, prefix: list[str] | None = None) -> str:
            pref = prefix or []
            for ptype in ("001F", "001E"):
                target = pref + [f"__substg1.0_{prop_id_hex.upper()}{ptype}"]
                if ole.exists(target):
                    try:
                        return _decode_mapi_string(ole.openstream(target).read(), ptype)
                    except Exception:
                        continue
            return ""

        def _read_binary(prop_id_hex: str, prefix: list[str] | None = None) -> bytes:
            pref = prefix or []
            target = pref + [f"__substg1.0_{prop_id_hex.upper()}0102"]
            if ole.exists(target):
                try:
                    return ole.openstream(target).read()
                except Exception:
                    return b""
            return b""

        subject = _read_prop("0037")
        sender_name = _read_prop("0C1A")
        sender_email = _read_prop("0C1F") or _read_prop("5D01") or _read_prop("0065")
        if sender_name and sender_email and sender_email.lower() not in sender_name.lower():
            sender = f"{sender_name} <{sender_email}>"
        else:
            sender = sender_name or sender_email
        recipient = _read_prop("0E04")
        cc = _read_prop("0E03")

        date_str = ""
        if ole.exists("__properties_version1.0"):
            try:
                raw_props = ole.openstream("__properties_version1.0").read()
                ts_map = _parse_msg_properties_timestamps(raw_props, header_size=32)
                ft = ts_map.get(0x0E06) or ts_map.get(0x0039) or ts_map.get(0x3007)
                if ft:
                    date_str = _filetime_to_iso(ft) or ""
            except Exception:
                pass

        body_text = _read_prop("1000")
        if not body_text:
            html_str = _read_prop("1013")
            if not html_str:
                html_bin = _read_binary("1013")
                if html_bin:
                    html_str = html_bin.decode("utf-8", errors="replace")
            if html_str:
                _, h_passages = _extract_html_text_to_passages(html_str)
                body_text = "\n\n".join(p.content for p in h_passages if p.content)

        # Discover embedded attachment storages (__attach_version1.0_#00000000, etc.)
        attach_storages: list[str] = sorted(
            {s[0] for s in streams if len(s) >= 2 and s[0].startswith("__attach_version1.0_")}
        )
        attachment_names: list[str] = []
        attachment_payloads: list[tuple[str, bytes]] = []
        for st_name in attach_storages:
            att_fname = _read_prop("3707", [st_name]) or _read_prop("3704", [st_name])
            if att_fname:
                attachment_names.append(att_fname)
                att_bytes = _read_binary("3701", [st_name])
                if att_bytes:
                    attachment_payloads.append((att_fname, att_bytes))

        header_lines: list[str] = []
        if subject:
            header_lines.append(f"Subject: {subject}")
        if sender:
            header_lines.append(f"From: {sender}")
        if recipient:
            header_lines.append(f"To: {recipient}")
        if cc:
            header_lines.append(f"Cc: {cc}")
        if date_str:
            header_lines.append(f"Date: {date_str}")
        if attachment_names:
            header_lines.append("Attachments: " + ", ".join(dict.fromkeys(attachment_names)))

        sections: list[str] = []
        if header_lines:
            sections.append("\n".join(header_lines))
        if body_text:
            sections.append(re.sub(r"\r\n?", "\n", body_text).strip())

        combined = "\n\n".join(sections).strip()
        short_subj = subject if len(subject) <= 60 else subject[:57] + "..."
        base_loc = f'Email — "{short_subj}"' if short_subj else "Outlook Email"
        if date_str:
            base_loc = f"{base_loc} ({date_str[:10]})"

        email_meta: dict[str, Any] = {
            "subject": subject or None,
            "from": sender or None,
            "to": recipient or None,
            "date": date_str or None,
        }

        passages: list[ExtractedPassage] = []
        if combined:
            chunks = _chunk_text_segments(combined)
            for idx, chunk in enumerate(chunks, start=1):
                loc = base_loc if len(chunks) == 1 else f"{base_loc} (Part {idx})"
                passages.append(ExtractedPassage(location=loc, content=chunk, metadata=dict(email_meta)))

        # Extract text from supported embedded attachments too
        for att_fname, att_bytes in attachment_payloads:
            passages.extend(
                _extract_embedded_attachment_passages(att_fname, att_bytes, base_loc, email_meta)
            )

        if not passages:
            return ExtractionOutcome(status="skipped", message="Outlook MSG file has no readable text.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} passage(s) from Outlook MSG.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read MSG ({type(exc).__name__}: {exc})",
        )
    finally:
        if ole is not None:
            try:
                ole.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Pure-Python MS-PST NDB/LTP Reader (Unicode 64-bit & ANSI 32-bit PST files)
# ---------------------------------------------------------------------------

def _pst_decrypt(data: bytes, crypt_method: int) -> bytes:
    if crypt_method == 1:  # Permutative (NDB_CRYPT_PERMUTE)
        return data.translate(_PST_PERMUTE_DECODE_EXACT)
    return data


class _PurePythonPstReader:
    """Minimal spec-compliant MS-PST reader extracting folders and email messages without C dependencies."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.fh = path.open("rb")
        self.file_size = path.stat().st_size
        header = self.fh.read(600)
        if len(header) < 564 or header[:4] != b"!BDN":
            self.fh.close()
            raise ValueError("Not a valid Outlook PST file (missing !BDN header).")
        self.w_ver = struct.unpack_from("<H", header, 10)[0]
        self.is_unicode = self.w_ver >= 23

        if self.is_unicode:
            # Unicode PST (64-bit): root starts at offset 180; bCryptMethod at 513
            self.nbt_root_off = struct.unpack_from("<Q", header, 224)[0]
            self.bbt_root_off = struct.unpack_from("<Q", header, 240)[0]
            self.crypt_method = header[513]
        else:
            # ANSI PST (32-bit): root starts at offset 164; bCryptMethod at 461
            self.nbt_root_off = struct.unpack_from("<I", header, 188)[0]
            self.bbt_root_off = struct.unpack_from("<I", header, 196)[0]
            self.crypt_method = header[461]

        self.bbt: dict[int, tuple[int, int]] = {}  # normalized_bid -> (offset, size)
        self.nbt: dict[int, tuple[int, int, int]] = {}  # nid -> (data_bid, sub_bid, parent_nid)

    def close(self) -> None:
        try:
            self.fh.close()
        except Exception:
            pass

    def _read_at(self, offset: int, size: int) -> bytes:
        if offset < 0 or size <= 0 or offset + size > self.file_size:
            return b""
        self.fh.seek(offset)
        return self.fh.read(size)

    def _walk_btree(self, page_off: int, is_nbt: bool, visited: set[int]) -> None:
        if page_off <= 0 or page_off in visited or page_off + 512 > self.file_size:
            return
        visited.add(page_off)
        page = self._read_at(page_off, 512)
        if len(page) < 512:
            return
        if self.is_unicode:
            c_ent = page[488]
            cb_ent = page[490]
            c_level = page[491]
        else:
            c_ent = page[496]
            cb_ent = page[498]
            c_level = page[499]

        if cb_ent == 0 or c_ent * cb_ent > 488:
            return

        if c_level > 0:
            # Intermediate BTENTRY page
            for i in range(c_ent):
                pos = i * cb_ent
                if self.is_unicode and cb_ent >= 24:
                    child_off = struct.unpack_from("<Q", page, pos + 16)[0]
                elif not self.is_unicode and cb_ent >= 12:
                    child_off = struct.unpack_from("<I", page, pos + 8)[0]
                else:
                    continue
                self._walk_btree(child_off, is_nbt, visited)
        else:
            # Leaf page
            for i in range(c_ent):
                pos = i * cb_ent
                if is_nbt:
                    if self.is_unicode and cb_ent >= 32:
                        nid = struct.unpack_from("<Q", page, pos)[0] & 0xFFFFFFFF
                        bid_data = struct.unpack_from("<Q", page, pos + 8)[0] & ~1
                        bid_sub = struct.unpack_from("<Q", page, pos + 16)[0] & ~1
                        parent_nid = struct.unpack_from("<I", page, pos + 24)[0]
                    elif not self.is_unicode and cb_ent >= 16:
                        nid = struct.unpack_from("<I", page, pos)[0]
                        bid_data = struct.unpack_from("<I", page, pos + 4)[0] & ~1
                        bid_sub = struct.unpack_from("<I", page, pos + 8)[0] & ~1
                        parent_nid = struct.unpack_from("<I", page, pos + 12)[0]
                    else:
                        continue
                    self.nbt[nid] = (bid_data, bid_sub, parent_nid)
                else:
                    if self.is_unicode and cb_ent >= 24:
                        bid = struct.unpack_from("<Q", page, pos)[0] & ~1
                        ib = struct.unpack_from("<Q", page, pos + 8)[0]
                        cb = struct.unpack_from("<H", page, pos + 16)[0]
                    elif not self.is_unicode and cb_ent >= 12:
                        bid = struct.unpack_from("<I", page, pos)[0] & ~1
                        ib = struct.unpack_from("<I", page, pos + 4)[0]
                        cb = struct.unpack_from("<H", page, pos + 8)[0]
                    else:
                        continue
                    self.bbt[bid] = (ib, cb)

    def load_indices(self) -> None:
        self._walk_btree(self.bbt_root_off, is_nbt=False, visited=set())
        self._walk_btree(self.nbt_root_off, is_nbt=True, visited=set())

    def _read_data_block(self, bid: int, depth: int = 0) -> bytes:
        if bid <= 0 or depth > 3:
            return b""
        entry = self.bbt.get(bid & ~1)
        if not entry:
            return b""
        ib, cb = entry
        raw = self._read_at(ib, cb)
        if not raw:
            return b""

        # Internal block (bit 1 of BID set -> XBLOCK/XXBLOCK or SLBLOCK)
        is_internal = bool(bid & 0x02)
        if is_internal and len(raw) >= 8 and raw[0] == 0x01:
            b_type = raw[0]
            c_level = raw[1]
            c_ent = struct.unpack_from("<H", raw, 2)[0]
            if b_type == 0x01 and c_level in (1, 2):
                out = bytearray()
                step = 8 if self.is_unicode else 4
                for i in range(c_ent):
                    p = 8 + i * step
                    if p + step > len(raw):
                        break
                    child_bid = (
                        struct.unpack_from("<Q", raw, p)[0]
                        if self.is_unicode
                        else struct.unpack_from("<I", raw, p)[0]
                    )
                    out.extend(self._read_data_block(child_bid, depth + 1))
                return bytes(out)

        return _pst_decrypt(raw, self.crypt_method)

    def _read_subnodes(self, sub_bid: int, depth: int = 0) -> dict[int, int]:
        """Return {sub_nid: data_bid} from an SLBLOCK/SIBLOCK subnode tree."""
        if sub_bid <= 0 or depth > 3:
            return {}
        entry = self.bbt.get(sub_bid & ~1)
        if not entry:
            return {}
        raw = self._read_at(entry[0], entry[1])
        if len(raw) < 8 or raw[0] != 0x02:
            return {}
        c_level = raw[1]
        c_ent = struct.unpack_from("<H", raw, 2)[0]
        result: dict[int, int] = {}
        if c_level == 0:
            step = 24 if self.is_unicode else 12
            for i in range(c_ent):
                p = 8 + i * step
                if p + step > len(raw):
                    break
                if self.is_unicode:
                    snid = struct.unpack_from("<Q", raw, p)[0] & 0xFFFFFFFF
                    sbid = struct.unpack_from("<Q", raw, p + 8)[0] & ~1
                else:
                    snid = struct.unpack_from("<I", raw, p)[0]
                    sbid = struct.unpack_from("<I", raw, p + 4)[0] & ~1
                result[snid] = sbid
        else:
            step = 16 if self.is_unicode else 8
            for i in range(c_ent):
                p = 8 + i * step
                if p + step > len(raw):
                    break
                child_bid = (
                    struct.unpack_from("<Q", raw, p + 8)[0]
                    if self.is_unicode
                    else struct.unpack_from("<I", raw, p + 4)[0]
                )
                result.update(self._read_subnodes(child_bid, depth + 1))
        return result

    def _parse_property_context(self, data: bytes, subnodes: dict[int, int]) -> dict[int, Any]:
        """Parse an LTP Heap-on-Node (HN) Property Context (bClientSig == 0xBC)."""
        if len(data) < 12:
            return {}
        ib_hnpm = struct.unpack_from("<H", data, 0)[0]
        b_sig = data[2]
        b_client_sig = data[3]
        hid_user_root = struct.unpack_from("<I", data, 4)[0]
        if b_sig != 0xEC or b_client_sig != 0xBC:
            return {}

        def _get_hn_item(hid: int) -> bytes:
            if (hid & 0x1F) != 0:
                return b""
            blk_idx = (hid >> 16) & 0xFFFF
            if blk_idx != 0:
                return b""
            hid_idx = ((hid >> 5) & 0x07FF) - 1
            if hid_idx < 0 or ib_hnpm + 4 > len(data):
                return b""
            c_alloc = struct.unpack_from("<H", data, ib_hnpm)[0]
            if hid_idx >= c_alloc:
                return b""
            off_tbl = ib_hnpm + 4
            if off_tbl + (hid_idx + 2) * 2 > len(data):
                return b""
            start = struct.unpack_from("<H", data, off_tbl + hid_idx * 2)[0]
            end = struct.unpack_from("<H", data, off_tbl + (hid_idx + 1) * 2)[0]
            if 0 <= start < end <= len(data):
                return data[start:end]
            return b""

        def _resolve_value_bytes(val_hid: int) -> bytes:
            if val_hid == 0:
                return b""
            if (val_hid & 0x1F) == 0:
                return _get_hn_item(val_hid)
            # Subnode reference (NID)
            sbid = subnodes.get(val_hid)
            if sbid:
                return self._read_data_block(sbid)
            return b""

        bth_hdr = _get_hn_item(hid_user_root)
        if len(bth_hdr) < 8 or bth_hdr[0] != 0xB5:
            return {}
        cb_key = bth_hdr[1]
        cb_ent = bth_hdr[2]
        b_idx_levels = bth_hdr[3]
        hid_root = struct.unpack_from("<I", bth_hdr, 4)[0]
        if cb_key != 2 or cb_ent != 6 or hid_root == 0:
            return {}

        props: dict[int, Any] = {}

        def _walk_bth(hid: int, level: int) -> None:
            raw_node = _get_hn_item(hid)
            if not raw_node:
                return
            if level > 0:
                step = cb_key + 4
                for pos in range(0, len(raw_node) - step + 1, step):
                    child_hid = struct.unpack_from("<I", raw_node, pos + cb_key)[0]
                    _walk_bth(child_hid, level - 1)
            else:
                step = cb_key + cb_ent  # 8 bytes: wPropId (2) + wPropType (2) + dwValueHnid (4)
                for pos in range(0, len(raw_node) - step + 1, step):
                    prop_id, prop_type, dw_val = struct.unpack_from("<HHI", raw_node, pos)
                    if prop_type == 0x001F:  # UTF-16LE string
                        vb = _resolve_value_bytes(dw_val)
                        props[prop_id] = vb.decode("utf-16-le", errors="replace").replace("\x00", "").strip()
                    elif prop_type == 0x001E:  # ANSI string
                        vb = _resolve_value_bytes(dw_val)
                        props[prop_id] = vb.decode("cp1252", errors="replace").replace("\x00", "").strip()
                    elif prop_type == 0x0040:  # FILETIME (8 bytes stored in HN/subnode)
                        vb = _resolve_value_bytes(dw_val)
                        if len(vb) >= 8:
                            ft = struct.unpack_from("<Q", vb, 0)[0]
                            props[prop_id] = _filetime_to_iso(ft)
                    elif prop_type == 0x0102:  # Binary (e.g. HTML body 0x1013)
                        if prop_id in (0x1013,):
                            props[prop_id] = _resolve_value_bytes(dw_val)

        _walk_bth(hid_root, b_idx_levels)
        return props

    def iter_messages(self) -> list[dict[str, Any]]:
        self.load_indices()

        # First resolve folder names (NID type 0x02 == NID_TYPE_NORMAL_FOLDER)
        folder_names: dict[int, str] = {}
        for nid, (bid_data, bid_sub, _parent) in self.nbt.items():
            if (nid & 0x1F) == 0x02 and bid_data:
                raw = self._read_data_block(bid_data)
                subs = self._read_subnodes(bid_sub) if bid_sub else {}
                props = self._parse_property_context(raw, subs)
                name = str(props.get(0x3001) or "").strip()
                if name:
                    folder_names[nid] = name

        # Now extract messages (NID type 0x04 == NID_TYPE_NORMAL_MESSAGE)
        messages: list[dict[str, Any]] = []
        for nid, (bid_data, bid_sub, parent_nid) in self.nbt.items():
            if len(messages) >= _MAX_PST_MESSAGES:
                break
            if (nid & 0x1F) != 0x04 or not bid_data:
                continue
            raw = self._read_data_block(bid_data)
            subs = self._read_subnodes(bid_sub) if bid_sub else {}
            props = self._parse_property_context(raw, subs)
            if not props:
                continue

            subject = str(props.get(0x0037) or "").strip()
            sender_name = str(props.get(0x0C1A) or "").strip()
            sender_email = str(props.get(0x0C1F) or props.get(0x5D01) or "").strip()
            if sender_name and sender_email and sender_email.lower() not in sender_name.lower():
                sender = f"{sender_name} <{sender_email}>"
            else:
                sender = sender_name or sender_email
            to = str(props.get(0x0E04) or "").strip()
            cc = str(props.get(0x0E03) or "").strip()
            date_str = str(props.get(0x0E06) or props.get(0x0039) or "").strip()
            body = str(props.get(0x1000) or "").strip()
            html_raw = props.get(0x1013)

            if not any((subject, body, html_raw, sender)):
                continue

            messages.append(
                {
                    "nid": nid,
                    "folder": folder_names.get(parent_nid, "Inbox"),
                    "subject": subject,
                    "from": sender,
                    "to": to,
                    "cc": cc,
                    "date": date_str,
                    "body": body,
                    "html": html_raw,
                }
            )
        return messages


def _extract_pst_with_pypff(path: Path) -> list[ExtractedPassage] | None:
    """Use optional libpff/pypff if installed for comprehensive PST + attachment parsing."""
    try:
        import pypff  # type: ignore[import-not-found]
    except ImportError:
        return None

    from src.extractors import _chunk_text_segments, _extract_html_text_to_passages

    pst = pypff.file()
    passages: list[ExtractedPassage] = []
    try:
        pst.open(str(path))
        root = pst.get_root_folder()
        if root is None:
            return []

        def _walk_folder(folder: Any, prefix: str) -> None:
            fname = (folder.name or "").strip()
            cur_path = f"{prefix}/{fname}" if (prefix and fname) else (fname or prefix or "Root")
            num_msgs = getattr(folder, "number_of_sub_messages", 0) or 0
            for i in range(num_msgs):
                if len(passages) >= _MAX_PST_MESSAGES:
                    return
                try:
                    msg = folder.get_sub_message(i)
                except Exception:
                    continue
                subj = (getattr(msg, "subject", None) or "").strip()
                sender = (getattr(msg, "sender_name", None) or "").strip()
                dt = getattr(msg, "delivery_time", None) or getattr(msg, "client_submit_time", None)
                date_str = dt.strftime("%Y-%m-%d %H:%M:%S UTC") if dt else ""
                body = (getattr(msg, "plain_text_body", None) or b"")
                if isinstance(body, bytes):
                    body = body.decode("utf-8", errors="replace").strip()
                if not body:
                    html_b = getattr(msg, "html_body", None) or b""
                    if isinstance(html_b, bytes):
                        html_b = html_b.decode("utf-8", errors="replace")
                    if html_b:
                        _, hp = _extract_html_text_to_passages(html_b)
                        body = "\n\n".join(p.content for p in hp if p.content)
                if not subj and not body:
                    continue
                short_s = subj if len(subj) <= 55 else subj[:52] + "..."
                loc = f'PST "{cur_path}" — Email: "{short_s or "(No Subject)"}"'
                if date_str:
                    loc = f"{loc} ({date_str[:10]})"
                hdrs = [x for x in [
                    f"Folder: {cur_path}",
                    f"Subject: {subj}" if subj else "",
                    f"From: {sender}" if sender else "",
                    f"Date: {date_str}" if date_str else "",
                ] if x]
                full = "\n".join(hdrs) + (f"\n\n{body}" if body else "")
                meta = {"subject": subj or None, "from": sender or None, "date": date_str or None, "pst_folder": cur_path}
                for part_idx, ch in enumerate(_chunk_text_segments(full), start=1):
                    p_loc = loc if part_idx == 1 else f"{loc} (Part {part_idx})"
                    passages.append(ExtractedPassage(location=p_loc, content=ch, metadata=dict(meta)))

                # Extract embedded PST attachments
                n_att = getattr(msg, "number_of_attachments", 0) or 0
                for a_idx in range(n_att):
                    try:
                        att = msg.get_attachment(a_idx)
                        att_name = (getattr(att, "name", None) or "").strip()
                        att_size = getattr(att, "size", 0) or 0
                        if att_name and 0 < att_size <= _MAX_ATTACHMENT_BYTES:
                            att_bytes = att.read_buffer(att_size)
                            passages.extend(_extract_embedded_attachment_passages(att_name, att_bytes, loc, meta))
                    except Exception:
                        continue

            num_sub = getattr(folder, "number_of_sub_folders", 0) or 0
            for j in range(num_sub):
                try:
                    _walk_folder(folder.get_sub_folder(j), cur_path)
                except Exception:
                    continue

        _walk_folder(root, "")
        return passages
    finally:
        try:
            pst.close()
        except Exception:
            pass


def _extract_pst_with_readpst(path: Path) -> list[ExtractedPassage] | None:
    """Use optional readpst CLI if installed on PATH."""
    exe = shutil.which("readpst")
    if not exe:
        return None
    from src.extractors import extract_eml

    tmp_dir = Path(tempfile.mkdtemp(prefix="filefetch_pst_"))
    try:
        proc = subprocess.run(
            [exe, "-r", "-e", "-o", str(tmp_dir), str(path)],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        if proc.returncode != 0:
            return None
        passages: list[ExtractedPassage] = []
        for eml_file in sorted(tmp_dir.rglob("*.eml")):
            rel_folder = str(eml_file.parent.relative_to(tmp_dir)).replace("\\", "/")
            out = extract_eml(eml_file)
            if out.status == "indexed":
                for p in out.passages:
                    p.location = f'PST "{rel_folder}" — {p.location}'
                    p.metadata["pst_folder"] = rel_folder
                    passages.append(p)
        return passages
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def extract_pst(path: Path) -> ExtractionOutcome:
    """Extract emails and metadata from Microsoft Outlook .pst archives (pypff -> readpst -> pure Python)."""
    from src.extractors import _chunk_text_segments, _extract_html_text_to_passages

    try:
        head = path.read_bytes()[:16]
    except Exception as exc:
        return ExtractionOutcome(status="failed", passages=[], message=f"Cannot read PST ({exc})")
    if len(head) < 4 or head[:4] != b"!BDN":
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message="File is not a valid Outlook PST archive (missing !BDN signature).",
        )

    try:
        # 1. Prefer pypff / readpst if installed on host
        passages = _extract_pst_with_pypff(path)
        if passages is None:
            passages = _extract_pst_with_readpst(path)

        # 2. Pure-Python MS-PST NDB/LTP reader fallback (zero external dependencies)
        if passages is None:
            reader = _PurePythonPstReader(path)
            try:
                msgs = reader.iter_messages()
            finally:
                reader.close()

            passages = []
            for m in msgs:
                subj = m["subject"]
                folder = m["folder"]
                sender = m["from"]
                to = m["to"]
                cc = m["cc"]
                date_str = m["date"]
                body = m["body"]
                if not body and m.get("html"):
                    html_val = m["html"]
                    html_str = (
                        html_val.decode("utf-8", errors="replace")
                        if isinstance(html_val, (bytes, bytearray))
                        else str(html_val)
                    )
                    _, hp = _extract_html_text_to_passages(html_str)
                    body = "\n\n".join(p.content for p in hp if p.content)

                hdr_lines = [
                    x
                    for x in [
                        f"Folder: {folder}" if folder else "",
                        f"Subject: {subj}" if subj else "",
                        f"From: {sender}" if sender else "",
                        f"To: {to}" if to else "",
                        f"Cc: {cc}" if cc else "",
                        f"Date: {date_str}" if date_str else "",
                    ]
                    if x
                ]
                combined = "\n".join(hdr_lines)
                if body:
                    combined = f"{combined}\n\n{re.sub(r'\r\n?', '\n', body).strip()}" if combined else body
                if not combined.strip():
                    continue

                short_s = subj if len(subj) <= 55 else subj[:52] + "..."
                base_loc = f'PST "{folder}" — Email: "{short_s or "(No Subject)"}"'
                if date_str:
                    base_loc = f"{base_loc} ({date_str[:10]})"

                meta = {
                    "subject": subj or None,
                    "from": sender or None,
                    "to": to or None,
                    "date": date_str or None,
                    "pst_folder": folder,
                    "pst_nid": m["nid"],
                }
                chunks = _chunk_text_segments(combined)
                for idx, ch in enumerate(chunks, start=1):
                    loc = base_loc if len(chunks) == 1 else f"{base_loc} (Part {idx})"
                    passages.append(ExtractedPassage(location=loc, content=ch, metadata=dict(meta)))

        if not passages:
            return ExtractionOutcome(status="skipped", message="Outlook PST archive has no readable email messages.")

        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"Indexed {len(passages)} email passage(s) from Outlook PST archive.",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Failed to read PST ({type(exc).__name__}: {exc})",
        )
