"""Speech-to-text (STT) and text-to-speech (TTS) for the mock interview.

Layered backends with graceful fallbacks — each layer is optional:

STT ``transcribe(wav_bytes)``:
  1. ``faster-whisper`` (OpenAI Whisper models, CTranslate2-optimised) — offline, accurate.
  2. ``SpeechRecognition`` + Google Web Speech — online, no API key.

TTS ``synthesize(text)``:
  1. ``edge-tts`` — Microsoft Edge neural voices, free, high-quality (via subprocess).
  2. macOS ``say`` — offline, native (used when available).
  3. ``gTTS`` — online MP3 fallback.

Both public functions never raise: they return ``""`` / ``None`` on failure so the
UI can degrade gracefully.
"""
from __future__ import annotations

import io
import logging
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

_WHISPER_MODEL = None
_WHISPER_TRIED = False


# --------------------------------------------------------------------------- #
# Speech-to-text
# --------------------------------------------------------------------------- #
def _get_whisper():
    global _WHISPER_MODEL, _WHISPER_TRIED
    if _WHISPER_TRIED:
        return _WHISPER_MODEL
    _WHISPER_TRIED = True
    try:
        from faster_whisper import WhisperModel

        _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")
        logger.info("Loaded faster-whisper 'base' model (OpenAI Whisper) for offline STT.")
    except Exception as exc:  # noqa: BLE001
        logger.info("faster-whisper unavailable (%s); will try online STT.", exc)
        _WHISPER_MODEL = None
    return _WHISPER_MODEL


def _transcribe_whisper(wav_bytes: bytes) -> str | None:
    model = _get_whisper()
    if model is None:
        return None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(wav_bytes)
            fh.flush()
            tmp_path = fh.name
        segments, _ = model.transcribe(tmp_path, beam_size=1)
        text = " ".join(seg.text for seg in segments).strip()
        Path(tmp_path).unlink(missing_ok=True)
        return text
    except Exception as exc:  # noqa: BLE001
        logger.warning("Whisper transcription failed: %s", exc)
        return None


def _transcribe_google(wav_bytes: bytes) -> str | None:
    try:
        import speech_recognition as sr
    except ImportError:
        return None
    recognizer = sr.Recognizer()
    try:
        with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
            audio = recognizer.record(source)
        return recognizer.recognize_google(audio)
    except sr.UnknownValueError:
        return ""
    except Exception as exc:  # noqa: BLE001
        logger.warning("Google STT failed: %s", exc)
        return None


def transcribe(wav_bytes: bytes) -> str:
    """Transcribe WAV audio to text. Returns "" if no backend succeeds."""
    if not wav_bytes:
        return ""
    for backend in (_transcribe_whisper, _transcribe_google):
        result = backend(wav_bytes)
        if result is not None:
            return result.strip()
    return ""


def stt_available() -> bool:
    try:
        import speech_recognition  # noqa: F401
        return True
    except ImportError:
        return _get_whisper() is not None


# --------------------------------------------------------------------------- #
# Text-to-speech
# --------------------------------------------------------------------------- #
def _tts_edge(text: str) -> tuple[bytes, str] | None:
    """High-quality neural TTS via edge-tts CLI (subprocess — avoids async issues)."""
    edge_cli = shutil.which("edge-tts")
    if not edge_cli:
        edge_cli = shutil.which("edge-tts", path=str(Path(sys.executable).parent))
    if not edge_cli:
        try:
            import edge_tts  # noqa: F401
            edge_cli = str(Path(sys.executable).parent / "edge-tts")
        except ImportError:
            return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "speech.mp3"
            subprocess.run(
                [sys.executable, "-m", "edge_tts",
                 "--voice", "en-US-AriaNeural",
                 "--text", text,
                 "--write-media", str(out)],
                check=True, capture_output=True, timeout=30,
            )
            if out.exists() and out.stat().st_size > 0:
                return out.read_bytes(), "audio/mp3"
            return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("edge-tts failed: %s", exc)
        return None


def _tts_macos(text: str) -> tuple[bytes, str] | None:
    if platform.system() != "Darwin" or not shutil.which("say"):
        return None
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "speech.wav"
        try:
            subprocess.run(
                ["say", "-o", str(out), "--data-format=LEI16@22050", text],
                check=True, capture_output=True, timeout=30,
            )
            return out.read_bytes(), "audio/wav"
        except Exception as exc:  # noqa: BLE001
            logger.warning("macOS say TTS failed: %s", exc)
            return None


def _tts_gtts(text: str) -> tuple[bytes, str] | None:
    try:
        from gtts import gTTS
    except ImportError:
        return None
    try:
        buf = io.BytesIO()
        gTTS(text=text, lang="en").write_to_fp(buf)
        return buf.getvalue(), "audio/mp3"
    except Exception as exc:  # noqa: BLE001
        logger.warning("gTTS failed: %s", exc)
        return None


def synthesize(text: str, max_chars: int = 600) -> tuple[bytes, str] | None:
    """Synthesise speech. Returns ``(audio_bytes, mime)`` or ``None`` on failure."""
    text = (text or "").strip()
    if not text:
        return None
    text = text[:max_chars]
    for backend in (_tts_edge, _tts_macos, _tts_gtts):
        result = backend(text)
        if result is not None:
            return result
    return None


def tts_available() -> bool:
    try:
        import edge_tts  # noqa: F401
        return True
    except ImportError:
        pass
    if platform.system() == "Darwin" and shutil.which("say"):
        return True
    try:
        import gtts  # noqa: F401
        return True
    except ImportError:
        return False
