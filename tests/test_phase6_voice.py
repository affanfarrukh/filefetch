"""Phase 6 tests: 100% local offline Voice STT & TTS (English + Hindi) and FastAPI endpoints."""

from __future__ import annotations

import base64
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.server import create_app
from src.voice import (
    clean_text_for_speech,
    detect_speech_language,
    get_voice_status,
    synthesize_speech_wav,
)
from tests.conftest import MockOllamaClient


def _make_minimal_wav_bytes(num_samples: int = 800, sample_rate: int = 16000) -> bytes:
    """Create a valid minimal 16-bit mono PCM WAV buffer."""
    data_size = num_samples * 2
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + b"\x00" * data_size


def test_clean_text_for_speech_and_language_detection() -> None:
    raw = "The **project approval** was signed on 14 March 2023 [S1, S2] and confirmed by email [S3]."
    cleaned = clean_text_for_speech(raw)
    assert "[S1" not in cleaned
    assert "[S3]" not in cleaned
    assert "**" not in cleaned
    assert "14 March 2023" in cleaned

    assert detect_speech_language("परियोजना की मंजूरी 14 मार्च 2023 को हुई।") == "hi"
    assert detect_speech_language("When was the project approved?") == "en"
    assert detect_speech_language("Hello", requested="hi") == "hi"


def test_local_offline_tts_live_smoke() -> None:
    st = get_voice_status()
    if not st["tts_available"]:
        pytest.skip("No local offline TTS engine available in this environment.")

    wav_bytes, engine = synthesize_speech_wav("Project approval was signed on 14 March 2023 [S1].", language="en")
    assert len(wav_bytes) > 1000
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    assert engine in ("windows_sapi", "piper")


def test_voice_api_endpoints_status_transcribe_and_speak(tmp_path: Path, monkeypatch) -> None:
    app = create_app(db_path=tmp_path / "_idx" / "index.db", ollama_client=MockOllamaClient(available=False))  # type: ignore[arg-type]
    client = TestClient(app)

    # 1. Voice status endpoint
    r_st = client.get("/api/voice/status")
    assert r_st.status_code == 200
    st = r_st.json()
    assert "stt_engine" in st
    assert "tts_engine" in st

    # 2. Invalid non-WAV payload rejected cleanly with HTTP 400
    bad_b64 = base64.b64encode(b"NOT_A_WAV_FILE_PAYLOAD_AT_ALL_12345678901234567890").decode("ascii")
    r_bad = client.post("/api/voice/transcribe", json={"audio_wav_base64": bad_b64, "language": "en"})
    assert r_bad.status_code == 400

    # 3. Valid WAV transcription via mocked local engine (Hindi + English)
    monkeypatch.setattr(
        "src.voice._has_faster_whisper",
        lambda: True,
    )
    monkeypatch.setattr(
        "src.voice._transcribe_with_faster_whisper",
        lambda _p, lang: ("परियोजना की मंजूरी कब हुई?", "hi") if lang == "hi" else ("When was the MOM signed?", "en"),
    )

    good_b64 = base64.b64encode(_make_minimal_wav_bytes()).decode("ascii")
    r_en = client.post("/api/voice/transcribe", json={"audio_wav_base64": good_b64, "language": "en"})
    assert r_en.status_code == 200
    assert r_en.json()["text"] == "When was the MOM signed?"
    assert r_en.json()["engine"] == "faster_whisper"

    r_hi = client.post("/api/voice/transcribe", json={"audio_wav_base64": good_b64, "language": "hi"})
    assert r_hi.status_code == 200
    assert "मंजूरी" in r_hi.json()["text"]
    assert r_hi.json()["language"] == "hi"

    # 4. Speak endpoint returns valid WAV bytes
    if st["tts_available"]:
        r_spk = client.post(
            "/api/voice/speak",
            json={"text": "Final approval confirmed [S1].", "language": "en"},
        )
        assert r_spk.status_code == 200
        assert r_spk.headers["content-type"] == "audio/wav"
        assert r_spk.content[:4] == b"RIFF"
