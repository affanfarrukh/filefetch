"""100% Local Offline Multilingual OCR (Tesseract primary + Windows 10/11 WinRT fallback)."""

from __future__ import annotations

import csv
import io
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from src.config import (
    OCR_LANGUAGE_CATALOG,
    get_configured_ocr_languages,
    get_tessdata_dir,
    save_configured_ocr_languages,
)
from src.models import ExtractedPassage, ExtractionOutcome

LOW_OCR_CONFIDENCE_THRESHOLD = 75.0
TESSDATA_FAST_BASE_URL = "https://github.com/tesseract-ocr/tessdata_fast/raw/main"
TESSERACT_WIN_INSTALLER_URL = (
    "https://github.com/tesseract-ocr/tesseract/releases/download/5.5.0/tesseract-ocr-w64-setup-5.5.0.20241111.exe"
)

_PDFIUM_OCR_LOCK = threading.Lock()


def find_tesseract_executable() -> str | None:
    """Locate tesseract.exe on PATH or standard Windows install directories."""
    on_path = shutil.which("tesseract")
    if on_path:
        return on_path
    if os.name == "nt":
        candidates = [
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
            Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Tesseract-OCR" / "tesseract.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Tesseract-OCR" / "tesseract.exe",
        ]
        for cand in candidates:
            if cand.is_file():
                return str(cand)
    return None


def _system_tessdata_dir(tesseract_exe: str | None) -> Path | None:
    if not tesseract_exe:
        return None
    cand = Path(tesseract_exe).resolve().parent / "tessdata"
    return cand if cand.is_dir() else None


def get_installed_tesseract_languages() -> list[str]:
    """List installed Tesseract .traineddata language codes across system and FileFetch tessdata."""
    langs: set[str] = set()
    dirs: list[Path] = [get_tessdata_dir()]
    sys_dir = _system_tessdata_dir(find_tesseract_executable())
    if sys_dir is not None:
        dirs.append(sys_dir)

    for d in dirs:
        if not d.is_dir():
            continue
        for f in d.glob("*.traineddata"):
            code = f.stem.lower()
            if code and code != "osd":
                langs.add(code)
    return sorted(langs)


def get_windows_ocr_languages() -> list[dict[str, str]]:
    """Return installed Windows 10/11 WinRT OCR language packs (zero-download offline fallback)."""
    if os.name != "nt":
        return []
    ps_script = (
        "[void][Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime];"
        "foreach ($l in [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages) {"
        "  Write-Output ($l.LanguageTag + '|' + $l.DisplayName)"
        "}"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        out: list[dict[str, str]] = []
        for ln in (proc.stdout or "").splitlines():
            if "|" in ln:
                tag, name = ln.split("|", 1)
                out.append({"code": tag.strip(), "label": name.strip()})
        return out
    except Exception:
        return []


def get_ocr_status() -> dict[str, Any]:
    """Return full local OCR engine readiness, installed languages, and Indian language catalog."""
    tess_exe = find_tesseract_executable()
    tess_langs = get_installed_tesseract_languages() if tess_exe else []
    win_langs = get_windows_ocr_languages() if os.name == "nt" else []
    configured = get_configured_ocr_languages()

    if tess_exe:
        active_engine = "tesseract"
    elif win_langs:
        active_engine = "windows_ocr"
    else:
        active_engine = "none"

    catalog = [
        {
            "code": item["code"],
            "label": item["label"],
            "installed": item["code"] in tess_langs,
            "selected": item["code"] in configured,
        }
        for item in OCR_LANGUAGE_CATALOG
    ]
    return {
        "available": active_engine != "none",
        "active_engine": active_engine,
        "tesseract_installed": bool(tess_exe),
        "tesseract_executable": tess_exe,
        "tessdata_dir": str(get_tessdata_dir()),
        "installed_tesseract_languages": tess_langs,
        "windows_ocr_languages": win_langs,
        "selected_languages": configured,
        "language_catalog": catalog,
    }


def _resolve_tesseract_tessdata_and_langs(
    tesseract_exe: str, requested: list[str]
) -> tuple[Path | None, str]:
    """Ensure requested languages live in one tessdata folder (copying eng from system if needed)."""
    user_tess = get_tessdata_dir()
    sys_tess = _system_tessdata_dir(tesseract_exe)

    # Sync any missing requested traineddata from system tessdata into user_tess if user_tess has extra packs
    user_has_any = any(user_tess.glob("*.traineddata"))
    if user_has_any and sys_tess is not None:
        for code in requested:
            dst = user_tess / f"{code}.traineddata"
            src = sys_tess / f"{code}.traineddata"
            if not dst.is_file() and src.is_file():
                try:
                    shutil.copy2(src, dst)
                except OSError:
                    pass

    # Pick directory with best coverage of requested languages
    best_dir = user_tess if user_has_any else sys_tess
    available_in_dir: list[str] = []
    if best_dir is not None and best_dir.is_dir():
        for code in requested:
            if (best_dir / f"{code}.traineddata").is_file():
                available_in_dir.append(code)
    if not available_in_dir and sys_tess is not None and sys_tess.is_dir():
        best_dir = sys_tess
        for code in requested:
            if (sys_tess / f"{code}.traineddata").is_file():
                available_in_dir.append(code)
        if not available_in_dir and (sys_tess / "eng.traineddata").is_file():
            available_in_dir = ["eng"]
    if not available_in_dir:
        available_in_dir = ["eng"]

    return best_dir, "+".join(available_in_dir)


def _parse_tesseract_tsv(tsv_text: str) -> tuple[str, float]:
    """Reconstruct paragraphs/lines from Tesseract TSV output and compute mean word confidence."""
    reader = csv.DictReader(io.StringIO(tsv_text or ""), delimiter="\t")
    lines_by_key: dict[tuple[str, str, str], list[str]] = {}
    line_order: list[tuple[str, str, str]] = []
    confs: list[float] = []

    for row in reader:
        word = (row.get("text") or "").strip()
        if not word:
            continue
        try:
            c = float(row.get("conf") or -1)
        except ValueError:
            c = -1.0
        if c >= 0:
            confs.append(c)
        key = (
            row.get("block_num") or "0",
            row.get("par_num") or "0",
            row.get("line_num") or "0",
        )
        if key not in lines_by_key:
            lines_by_key[key] = []
            line_order.append(key)
        lines_by_key[key].append(word)

    output_lines: list[str] = []
    prev_block_par: tuple[str, str] | None = None
    for key in line_order:
        bp = (key[0], key[1])
        if prev_block_par is not None and bp != prev_block_par:
            output_lines.append("")
        output_lines.append(" ".join(lines_by_key[key]))
        prev_block_par = bp

    text = re.sub(r"\n{3,}", "\n\n", "\n".join(output_lines)).strip()
    avg_conf = round(sum(confs) / len(confs), 1) if confs else (80.0 if text else 0.0)
    return text, avg_conf


def _ocr_image_file_tesseract(
    image_path: Path, languages: list[str]
) -> tuple[str, float, str]:
    """Run local Tesseract CLI with TSV output to capture exact text + word-level confidence."""
    exe = find_tesseract_executable()
    if not exe:
        raise RuntimeError("Tesseract executable not found.")

    tess_dir, lang_arg = _resolve_tesseract_tessdata_and_langs(exe, languages)
    cmd = [exe, str(image_path), "stdout", "-l", lang_arg, "--oem", "1", "--psm", "3", "tsv"]
    if tess_dir is not None:
        cmd.extend(["--tessdata-dir", str(tess_dir)])

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    )
    if proc.returncode != 0 and not (proc.stdout or "").strip():
        err = (proc.stderr or "").strip()[:200]
        raise RuntimeError(f"Tesseract failed (code {proc.returncode}): {err}")

    text, avg_conf = _parse_tesseract_tsv(proc.stdout or "")
    return text, avg_conf, f"tesseract ({lang_arg})"


def _ocr_image_file_windows_winrt(image_path: Path) -> tuple[str, float, str]:
    """Zero-download offline Windows 10/11 WinRT OCR fallback."""
    if os.name != "nt":
        raise RuntimeError("Windows WinRT OCR is only available on Windows.")

    escaped_path = str(image_path.resolve()).replace("'", "''")
    ps_script = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[void][Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
[void][Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
[void][Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
[void][Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
}})[0]
function Await($WinRtTask, $ResultType) {{
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}}
$bytes = [System.IO.File]::ReadAllBytes('{escaped_path}')
$mem = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
$writer = [Windows.Storage.Streams.DataWriter]::new($mem.GetOutputStreamAt(0))
$writer.WriteBytes($bytes)
$null = Await ($writer.StoreAsync()) ([UInt32])
$mem.Seek(0)
$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($mem)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {{
    $langs = [Windows.Media.Ocr.OcrEngine]::AvailableRecognizerLanguages
    if ($langs.Count -gt 0) {{ $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langs[0]) }}
}}
if ($null -eq $engine) {{ throw 'No Windows OCR language pack available.' }}
$res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
foreach ($line in $res.Lines) {{ Write-Output $line.Text }}
"""
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    )
    if proc.returncode != 0:
        err = (proc.stderr or "").strip()[:200]
        raise RuntimeError(f"Windows OCR failed: {err}")

    text = re.sub(r"\r\n?", "\n", (proc.stdout or "")).strip()
    # Windows WinRT OcrResult does not expose a numeric score; estimate conservatively
    est_conf = 82.0 if len(text) >= 12 else (65.0 if text else 0.0)
    return text, est_conf, "windows_ocr"


def ocr_pil_image(
    pil_image: Any,
    languages: list[str] | None = None,
) -> tuple[str, float, str]:
    """Run local offline OCR on a PIL Image (Tesseract preferred, Windows WinRT OCR fallback)."""
    from PIL import ImageOps

    langs = languages or get_configured_ocr_languages()
    img = ImageOps.exif_transpose(pil_image)
    if img.mode not in ("RGB", "L"):
        img = img.convert("RGB")

    # Upscale tiny images slightly for cleaner OCR
    w, h = img.size
    if max(w, h) < 800 and min(w, h) > 0:
        scale = min(2.0, 1000.0 / max(w, h))
        img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))))

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="filefetch_ocr_", suffix=".png", delete=False) as tf:
            tmp_path = Path(tf.name)
        img.save(str(tmp_path), format="PNG")

        if find_tesseract_executable():
            return _ocr_image_file_tesseract(tmp_path, langs)
        if os.name == "nt":
            return _ocr_image_file_windows_winrt(tmp_path)
        raise RuntimeError("No local OCR engine installed (install Tesseract OCR).")
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _format_ocr_location(base: str, confidence: float) -> str:
    if confidence < LOW_OCR_CONFIDENCE_THRESHOLD:
        return f"{base} (OCR · Low confidence {round(confidence)}%)"
    return f"{base} (OCR · {round(confidence)}% conf)"


def extract_image_with_ocr(
    path: Path,
    languages: list[str] | None = None,
) -> ExtractionOutcome:
    """Perform offline OCR on JPG/PNG/TIFF/BMP/WEBP images (including multi-page TIFFs)."""
    from PIL import Image, ImageSequence
    from src.extractors import _chunk_text_segments

    try:
        passages: list[ExtractedPassage] = []
        confs: list[float] = []
        engine_used = ""

        with Image.open(str(path)) as img:
            frames = list(ImageSequence.Iterator(img))
            total_frames = len(frames)
            for idx, frame in enumerate(frames, start=1):
                text, conf, engine = ocr_pil_image(frame.copy(), languages=languages)
                engine_used = engine
                if not text:
                    continue
                confs.append(conf)
                base_loc = f"Page {idx}" if total_frames > 1 else "Image"
                chunks = _chunk_text_segments(text)
                for part_idx, chunk in enumerate(chunks, start=1):
                    loc_base = base_loc if len(chunks) == 1 else f"{base_loc} (Part {part_idx})"
                    passages.append(
                        ExtractedPassage(
                            location=_format_ocr_location(loc_base, conf),
                            content=chunk,
                            metadata={
                                "page": idx,
                                "total_pages": total_frames,
                                "ocr_used": True,
                                "ocr_confidence": conf,
                                "low_ocr_confidence": conf < LOW_OCR_CONFIDENCE_THRESHOLD,
                                "ocr_engine": engine,
                            },
                        )
                    )

        if not passages:
            return ExtractionOutcome(
                status="skipped",
                passages=[],
                message=f"Image OCR ({engine_used or 'local'}) found no readable text.",
            )

        avg_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
        warn = " (low confidence — verify original)" if avg_conf < LOW_OCR_CONFIDENCE_THRESHOLD else ""
        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"OCR indexed {len(passages)} passage(s) via {engine_used} (avg confidence {avg_conf}%{warn}).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Image OCR failed ({type(exc).__name__}: {exc})",
        )


def extract_pdf_with_ocr(
    path: Path,
    languages: list[str] | None = None,
    on_page: Callable[[int, int], None] | None = None,
) -> ExtractionOutcome:
    """Perform offline OCR on scanned PDF pages using pypdfium2 rendering + local OCR."""
    import pypdfium2 as pdfium
    from src.extractors import _chunk_text_segments

    doc = None
    try:
        with _PDFIUM_OCR_LOCK:
            doc = pdfium.PdfDocument(str(path))
            num_pages = len(doc)

        if num_pages == 0:
            return ExtractionOutcome(status="skipped", message="PDF has 0 pages.")

        passages: list[ExtractedPassage] = []
        confs: list[float] = []
        engine_used = ""

        for page_idx in range(1, num_pages + 1):
            if on_page is not None:
                on_page(page_idx, num_pages)

            native_text = ""
            pil_img = None
            with _PDFIUM_OCR_LOCK:
                page = doc[page_idx - 1]
                textpage = None
                try:
                    textpage = page.get_textpage()
                    native_text = re.sub(r"\r\n?", "\n", textpage.get_text_range() or "").strip()
                    if not native_text:
                        # Render scanned page at ~200 DPI for crisp English + Hindi/Indic OCR
                        bitmap = page.render(scale=200.0 / 72.0)
                        try:
                            pil_img = bitmap.to_pil()
                        finally:
                            try:
                                bitmap.close()
                            except Exception:
                                pass
                finally:
                    if textpage is not None:
                        try:
                            textpage.close()
                        except Exception:
                            pass
                    try:
                        page.close()
                    except Exception:
                        pass

            if native_text:
                chunks = _chunk_text_segments(native_text)
                for part_idx, chunk in enumerate(chunks, start=1):
                    loc = f"Page {page_idx}" if len(chunks) == 1 else f"Page {page_idx} (Part {part_idx})"
                    passages.append(
                        ExtractedPassage(
                            location=loc,
                            content=chunk,
                            metadata={"page": page_idx, "total_pages": num_pages, "ocr_used": False},
                        )
                    )
                continue

            if pil_img is not None:
                text, conf, engine = ocr_pil_image(pil_img, languages=languages)
                engine_used = engine
                if not text:
                    continue
                confs.append(conf)
                chunks = _chunk_text_segments(text)
                for part_idx, chunk in enumerate(chunks, start=1):
                    base = f"Page {page_idx}" if len(chunks) == 1 else f"Page {page_idx} (Part {part_idx})"
                    passages.append(
                        ExtractedPassage(
                            location=_format_ocr_location(base, conf),
                            content=chunk,
                            metadata={
                                "page": page_idx,
                                "total_pages": num_pages,
                                "ocr_used": True,
                                "ocr_confidence": conf,
                                "low_ocr_confidence": conf < LOW_OCR_CONFIDENCE_THRESHOLD,
                                "ocr_engine": engine,
                            },
                        )
                    )

        if not passages:
            return ExtractionOutcome(
                status="needs_ocr",
                passages=[],
                message="OCR found no readable text in this scanned PDF.",
            )

        avg_conf = round(sum(confs) / len(confs), 1) if confs else 100.0
        return ExtractionOutcome(
            status="indexed",
            passages=passages,
            message=f"OCR indexed {len(passages)} passage(s) across {num_pages} page(s) via {engine_used or 'local'} (avg confidence {avg_conf}%).",
        )
    except Exception as exc:
        return ExtractionOutcome(
            status="failed",
            passages=[],
            message=f"Scanned PDF OCR failed ({type(exc).__name__}: {exc})",
        )
    finally:
        if doc is not None:
            with _PDFIUM_OCR_LOCK:
                try:
                    doc.close()
                except Exception:
                    pass


def install_tesseract_and_languages_stream(
    languages: list[str] | None = None,
) -> Iterator[dict[str, Any]]:
    """Download/install Tesseract OCR (if missing) + requested tessdata_fast language packs."""
    import requests

    requested = [c.strip().lower() for c in (languages or ["eng", "hin"]) if c.strip()]
    if "eng" not in requested:
        requested.insert(0, "eng")

    try:
        # Step 1: Install Tesseract Windows binary if missing
        if os.name == "nt" and not find_tesseract_executable():
            tmp_dir = Path(tempfile.gettempdir())
            part_path = tmp_dir / "tesseract-setup.exe.part"
            setup_path = tmp_dir / "tesseract-setup.exe"
            yield {"phase": "downloading", "status": "Downloading Tesseract OCR installer (~40 MB)...", "percent": 5.0}
            with requests.get(TESSERACT_WIN_INSTALLER_URL, stream=True, timeout=(15.0, 60.0)) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_t = 0.0
                with part_path.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 128):
                        if not chunk:
                            continue
                        fh.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if now - last_t >= 0.35 or (total and done >= total):
                            last_t = now
                            pct = round(5.0 + 45.0 * (done / total), 1) if total else 25.0
                            yield {
                                "phase": "downloading",
                                "status": "Downloading Tesseract OCR installer...",
                                "completed": done,
                                "total": total,
                                "percent": pct,
                            }
            if setup_path.exists():
                setup_path.unlink()
            part_path.replace(setup_path)

            yield {"phase": "installing", "status": "Installing Tesseract OCR silently...", "percent": 55.0}
            proc = subprocess.run(
                [str(setup_path), "/S"],
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            try:
                setup_path.unlink()
            except OSError:
                pass
            if proc.returncode != 0 and not find_tesseract_executable():
                yield {"phase": "error", "error": f"Tesseract installer exited with code {proc.returncode}."}
                return

        # Step 2: Download requested tessdata_fast language packs locally
        tess_dir = get_tessdata_dir()
        tess_dir.mkdir(parents=True, exist_ok=True)
        for idx, code in enumerate(requested, start=1):
            dst = tess_dir / f"{code}.traineddata"
            pct_base = 60.0 + (35.0 * (idx - 1) / max(1, len(requested)))
            if dst.is_file() and dst.stat().st_size > 100_000:
                yield {
                    "phase": "downloading_lang",
                    "status": f"Language pack '{code}' already installed.",
                    "percent": round(pct_base, 1),
                }
                continue
            url = f"{TESSDATA_FAST_BASE_URL}/{code}.traineddata"
            yield {
                "phase": "downloading_lang",
                "status": f"Downloading OCR language pack '{code}' ({idx}/{len(requested)})...",
                "percent": round(pct_base, 1),
            }
            part_lang = tess_dir / f"{code}.traineddata.part"
            with requests.get(url, stream=True, timeout=(15.0, 60.0)) as resp:
                resp.raise_for_status()
                with part_lang.open("wb") as fh:
                    for chunk in resp.iter_content(chunk_size=1024 * 128):
                        if chunk:
                            fh.write(chunk)
            part_lang.replace(dst)

        save_configured_ocr_languages(requested)
        yield {
            "phase": "done",
            "status": f"Offline OCR ready with languages: {', '.join(requested)}.",
            "percent": 100.0,
        }
    except Exception as exc:
        yield {"phase": "error", "error": f"OCR setup failed: {exc}"}
