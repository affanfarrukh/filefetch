"""100% Local Offline Voice Engine: Speech-to-Text (STT) and Text-to-Speech (TTS).

Zero cloud APIs. All audio stays strictly on localhost:
- STT: prefers local `faster-whisper` or `whisper-cli` (English + Hindi + Indic),
       with zero-download offline Windows `System.Speech.Recognition` fallback.
- TTS: prefers local `piper` neural voices (if installed), with zero-download
       offline Windows SAPI (`System.Speech.Synthesis.SpeechSynthesizer`) fallback.
"""

from __future__ import annotations

import base64
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from src.config import get_data_dir

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_CITATION_TAG_RE = re.compile(r"\s*\[S\d+(?:\s*[,;]\s*S\d+)*\]")
_MARKDOWN_CLEAN_RE = re.compile(r"[`*_#]+")


def clean_text_for_speech(text: str, *, max_chars: int = 1800) -> str:
    """Strip inline [S#] citation tags and markdown markers so spoken answers sound natural."""
    cleaned = _CITATION_TAG_RE.sub("", text or "")
    cleaned = _MARKDOWN_CLEAN_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] + "."
    return cleaned


def detect_speech_language(text: str, requested: str | None = None) -> str:
    req = (requested or "auto").strip().lower()
    if req in ("hi", "hin", "hindi", "hi-in"):
        return "hi"
    if req in ("en", "eng", "english", "en-us", "en-in", "en-gb"):
        return "en"
    if _DEVANAGARI_RE.search(text or ""):
        return "hi"
    return "en"


def _find_whisper_cli() -> str | None:
    for name in ("whisper-cli", "whisper-cpp", "whisper"):
        found = shutil.which(name)
        if found:
            return found
    vdir = get_data_dir() / "voice"
    for cand in (vdir / "whisper-cli.exe", vdir / "main.exe"):
        if cand.is_file():
            return str(cand)
    return None


def _find_whisper_ggml_model() -> Path | None:
    vdir = get_data_dir() / "voice" / "models"
    if not vdir.is_dir():
        return None
    for pat in ("*ggml*small*.bin", "*ggml*base*.bin", "*ggml*medium*.bin", "*.bin"):
        matches = sorted(vdir.glob(pat))
        if matches:
            return matches[0]
    return None


def _has_faster_whisper() -> bool:
    try:
        import faster_whisper  # noqa: F401

        return True
    except ImportError:
        return False


def _find_piper_executable() -> str | None:
    found = shutil.which("piper")
    if found:
        return found
    cand = get_data_dir() / "voice" / "piper" / "piper.exe"
    return str(cand) if cand.is_file() else None


def _find_piper_model(lang: str) -> Path | None:
    vdir = get_data_dir() / "voice" / "piper"
    if not vdir.is_dir():
        return None
    prefix = "hi_" if lang == "hi" else "en_"
    for p in sorted(vdir.glob(f"{prefix}*.onnx")):
        return p
    for p in sorted(vdir.glob("*.onnx")):
        return p
    return None


def list_windows_tts_voices() -> list[dict[str, str]]:
    """Return locally installed Windows SAPI offline TTS voices."""
    if os.name != "nt":
        return []
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "foreach ($v in $s.GetInstalledVoices()) {"
        "  if ($v.Enabled) { Write-Output ($v.VoiceInfo.Culture.Name + '|' + $v.VoiceInfo.Name) }"
        "}"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        out: list[dict[str, str]] = []
        for ln in (proc.stdout or "").splitlines():
            if "|" in ln:
                culture, name = ln.split("|", 1)
                out.append({"culture": culture.strip(), "name": name.strip()})
        return out
    except Exception:
        return []


def list_windows_stt_recognizers() -> list[dict[str, str]]:
    """Return locally installed Windows offline System.Speech recognizers."""
    if os.name != "nt":
        return []
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "foreach ($r in [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()) {"
        "  Write-Output ($r.Culture.Name + '|' + $r.Description)"
        "}"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        out: list[dict[str, str]] = []
        for ln in (proc.stdout or "").splitlines():
            if "|" in ln:
                culture, desc = ln.split("|", 1)
                out.append({"culture": culture.strip(), "label": desc.strip()})
        return out
    except Exception:
        return []


def get_voice_status() -> dict[str, Any]:
    """Return local offline STT & TTS capabilities on this PC."""
    has_fw = _has_faster_whisper()
    whisper_cli = _find_whisper_cli()
    whisper_model = _find_whisper_ggml_model()
    win_stt = list_windows_stt_recognizers() if os.name == "nt" else []

    if has_fw:
        stt_engine = "faster_whisper"
    elif whisper_cli and whisper_model:
        stt_engine = "whisper_cli"
    elif win_stt:
        stt_engine = "windows_speech"
    else:
        stt_engine = "none"

    piper_exe = _find_piper_executable()
    piper_en = _find_piper_model("en")
    piper_hi = _find_piper_model("hi")
    win_tts = list_windows_tts_voices() if os.name == "nt" else []

    if piper_exe and (piper_en or piper_hi):
        tts_engine = "piper"
    elif win_tts:
        tts_engine = "windows_sapi"
    else:
        tts_engine = "none"

    hindi_stt_ready = bool(
        has_fw
        or (whisper_cli and whisper_model)
        or any(r["culture"].lower().startswith("hi") for r in win_stt)
    )
    hindi_tts_ready = bool(
        (piper_exe and piper_hi)
        or any(v["culture"].lower().startswith("hi") for v in win_tts)
    )

    return {
        "stt_available": stt_engine != "none",
        "stt_engine": stt_engine,
        "tts_available": tts_engine != "none",
        "tts_engine": tts_engine,
        "hindi_stt_ready": hindi_stt_ready,
        "hindi_tts_ready": hindi_tts_ready,
        "windows_tts_voices": win_tts,
        "windows_stt_recognizers": win_stt,
        "voice_dir": str(get_data_dir() / "voice"),
    }


def _transcribe_with_faster_whisper(wav_path: Path, language: str) -> tuple[str, str]:
    from faster_whisper import WhisperModel

    model_dir = get_data_dir() / "voice" / "faster_whisper"
    model_dir.mkdir(parents=True, exist_ok=True)
    model = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(model_dir))
    lang_arg = None if language == "auto" else language
    segments, info = model.transcribe(str(wav_path), language=lang_arg, vad_filter=True)
    text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    detected = getattr(info, "language", None) or (lang_arg or "en")
    return text, str(detected)


def _transcribe_with_whisper_cli(wav_path: Path, language: str) -> tuple[str, str]:
    exe = _find_whisper_cli()
    model = _find_whisper_ggml_model()
    if not exe or not model:
        raise RuntimeError("whisper-cli or GGML model not found.")
    cmd = [exe, "-m", str(model), "-f", str(wav_path), "-nt"]
    if language in ("en", "hi"):
        cmd.extend(["-l", language])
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
        raise RuntimeError(f"whisper-cli failed: {(proc.stderr or '').strip()[:200]}")
    text = re.sub(r"\s+", " ", (proc.stdout or "")).strip()
    return text, ("hi" if _DEVANAGARI_RE.search(text) else (language if language != "auto" else "en"))


def _transcribe_with_windows_speech(wav_path: Path, language: str) -> tuple[str, str]:
    if os.name != "nt":
        raise RuntimeError("Windows offline speech recognition is only available on Windows.")
    escaped = str(wav_path.resolve()).replace("'", "''")
    pref = "hi" if language == "hi" else "en"
    ps = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$recs = [System.Speech.Recognition.SpeechRecognitionEngine]::InstalledRecognizers()
if ($recs.Count -eq 0) {{ throw 'No Windows offline speech recognizer installed.' }}
$chosen = $recs | Where-Object {{ $_.Culture.TwoLetterISOLanguageName -eq '{pref}' }} | Select-Object -First 1
if ($null -eq $chosen) {{ $chosen = $recs[0] }}
$engine = New-Object System.Speech.Recognition.SpeechRecognitionEngine($chosen.Culture)
$engine.LoadGrammar((New-Object System.Speech.Recognition.DictationGrammar))
$engine.SetInputToWaveFile('{escaped}')
$parts = New-Object System.Collections.Generic.List[string]
while ($true) {{
    $res = $engine.Recognize()
    if ($null -eq $res) {{ break }}
    if ($res.Text) {{ $parts.Add($res.Text) }}
}}
$engine.Dispose()
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Write-Output ($parts -join ' ')
"""
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"Windows offline STT failed: {(proc.stderr or '').strip()[:200]}")
    text = re.sub(r"\s+", " ", (proc.stdout or "")).strip()
    return text, pref


def transcribe_wav_bytes(
    wav_bytes: bytes,
    *,
    language: str = "auto",
) -> dict[str, Any]:
    """Transcribe local WAV audio bytes completely offline."""
    if not wav_bytes or len(wav_bytes) < 44:
        raise ValueError("Audio recording is empty or too short.")
    if wav_bytes[:4] != b"RIFF":
        raise ValueError("Expected uncompressed WAV audio (RIFF header).")

    lang = (language or "auto").strip().lower()
    if lang not in ("auto", "en", "hi"):
        lang = "auto"

    tmp_wav = None
    try:
        with tempfile.NamedTemporaryFile(prefix="filefetch_stt_", suffix=".wav", delete=False) as tf:
            tf.write(wav_bytes)
            tmp_wav = Path(tf.name)

        if _has_faster_whisper():
            text, detected = _transcribe_with_faster_whisper(tmp_wav, lang)
            engine = "faster_whisper"
        elif _find_whisper_cli() and _find_whisper_ggml_model():
            text, detected = _transcribe_with_whisper_cli(tmp_wav, lang)
            engine = "whisper_cli"
        elif os.name == "nt":
            text, detected = _transcribe_with_windows_speech(tmp_wav, lang)
            engine = "windows_speech"
        else:
            raise RuntimeError("No local offline speech recognition engine available.")

        return {"ok": True, "text": text, "language": detected, "engine": engine}
    finally:
        if tmp_wav is not None and tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except OSError:
                pass


def transcribe_wav_base64(audio_wav_base64: str, *, language: str = "auto") -> dict[str, Any]:
    raw_b64 = (audio_wav_base64 or "").strip()
    if "," in raw_b64 and raw_b64.startswith("data:"):
        raw_b64 = raw_b64.split(",", 1)[1]
    try:
        wav_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        raise ValueError(f"Invalid base64 WAV audio payload: {exc}") from exc
    return transcribe_wav_bytes(wav_bytes, language=language)


def synthesize_speech_wav(
    text: str,
    *,
    language: str = "auto",
    rate: int = 0,
) -> tuple[bytes, str]:
    """Synthesize spoken WAV audio 100% locally (Piper neural preferred, Windows SAPI fallback)."""
    spoken = clean_text_for_speech(text)
    if not spoken:
        raise ValueError("No speakable text provided.")

    lang = detect_speech_language(spoken, requested=language)
    clamped_rate = max(-6, min(int(rate), 6))

    # 1. Local Piper neural TTS if installed
    piper_exe = _find_piper_executable()
    piper_model = _find_piper_model(lang) if piper_exe else None
    if piper_exe and piper_model:
        tmp_out = None
        try:
            with tempfile.NamedTemporaryFile(prefix="filefetch_tts_", suffix=".wav", delete=False) as tf:
                tmp_out = Path(tf.name)
            proc = subprocess.run(
                [piper_exe, "--model", str(piper_model), "--output_file", str(tmp_out)],
                input=spoken,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=45,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
            if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 44:
                return tmp_out.read_bytes(), "piper"
        finally:
            if tmp_out is not None and tmp_out.exists():
                try:
                    tmp_out.unlink()
                except OSError:
                    pass

    # 2. Zero-download offline Windows SAPI TTS
    if os.name != "nt":
        raise RuntimeError("No local offline TTS engine available.")

    tmp_txt = None
    tmp_wav = None
    try:
        with tempfile.NamedTemporaryFile(prefix="filefetch_tts_in_", suffix=".txt", delete=False) as tf:
            tf.write(spoken.encode("utf-8"))
            tmp_txt = Path(tf.name)
        with tempfile.NamedTemporaryFile(prefix="filefetch_tts_out_", suffix=".wav", delete=False) as wf:
            tmp_wav = Path(wf.name)

        esc_txt = str(tmp_txt.resolve()).replace("'", "''")
        esc_wav = str(tmp_wav.resolve()).replace("'", "''")
        ps = f"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$synth.Rate = {clamped_rate}
$voices = $synth.GetInstalledVoices() | Where-Object {{ $_.Enabled }}
$match = $voices | Where-Object {{ $_.VoiceInfo.Culture.TwoLetterISOLanguageName -eq '{lang}' }} | Select-Object -First 1
if ($null -ne $match) {{ $synth.SelectVoice($match.VoiceInfo.Name) }}
$synth.SetOutputToWaveFile('{esc_wav}')
$content = [System.IO.File]::ReadAllText('{esc_txt}', [System.Text.Encoding]::UTF8)
$synth.Speak($content)
$synth.SetOutputToNull()
$synth.Dispose()
"""
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=45,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
        )
        if proc.returncode != 0 or not tmp_wav.is_file() or tmp_wav.stat().st_size <= 44:
            raise RuntimeError(f"Windows SAPI TTS failed: {(proc.stderr or '').strip()[:200]}")
        return tmp_wav.read_bytes(), "windows_sapi"
    finally:
        for p in (tmp_txt, tmp_wav):
            if p is not None and p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
