"""Speech-to-text (STT) and text-to-speech (TTS) for the mock interview.

Layered backends with graceful fallbacks — each layer is optional:

STT ``transcribe(wav_bytes)``:
  1. ``faster-whisper`` (OpenAI Whisper, CTranslate2-optimised) — offline, accurate.
     Uses a configurable model (default ``small.en``), beam search, and **Silero
     VAD filtering** to strip silence/noise from real microphone recordings — the
     single biggest accuracy win for browser-captured audio.
  2. ``SpeechRecognition`` + Google Web Speech — online, no API key.

TTS ``synthesize(text)``:
  1. ``edge-tts`` — Microsoft Edge neural voices, free, high-quality.
  2. macOS ``say`` — offline, native.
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

from .config import get_settings

logger = logging.getLogger(__name__)

_WHISPER_MODEL = None
_WHISPER_TRIED = False


# --------------------------------------------------------------------------- #
# Speech-to-text
# --------------------------------------------------------------------------- #
def _resolve_device_compute() -> tuple[str, str]:
    """Pick the best (device, compute_type) for faster-whisper."""
    s = get_settings()
    device = s.whisper_device
    compute = s.whisper_compute_type
    if device == "auto":
        device = "cpu"
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                device = "cuda"
        except Exception:  # noqa: BLE001
            device = "cpu"
    if compute == "auto":
        # int8 is fast & accurate enough on CPU; float16 on GPU.
        compute = "float16" if device == "cuda" else "int8"
    return device, compute


def _get_whisper():
    global _WHISPER_MODEL, _WHISPER_TRIED
    if _WHISPER_TRIED:
        return _WHISPER_MODEL
    _WHISPER_TRIED = True
    s = get_settings()
    try:
        from faster_whisper import WhisperModel

        device, compute = _resolve_device_compute()
        _WHISPER_MODEL = WhisperModel(s.whisper_model, device=device, compute_type=compute)
        logger.info(
            "Loaded faster-whisper '%s' (device=%s, compute=%s) for offline STT.",
            s.whisper_model, device, compute,
        )
    except Exception as exc:  # noqa: BLE001
        logger.info("faster-whisper unavailable (%s); will try online STT.", exc)
        _WHISPER_MODEL = None
    return _WHISPER_MODEL


def _transcribe_whisper(wav_bytes: bytes) -> str | None:
    model = _get_whisper()
    if model is None:
        return None
    s = get_settings()
    # English-only models (".en") must not be given a language other than en.
    language = "en" if s.whisper_model.endswith(".en") else None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as fh:
            fh.write(wav_bytes)
            fh.flush()
            tmp_path = fh.name
        segments, _info = model.transcribe(
            tmp_path,
            beam_size=5,                    # beam search >> greedy for accuracy
            language=language,
            vad_filter=True,                # strip silence/noise (Silero VAD)
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            temperature=[0.0, 0.2, 0.4],    # fallback decoding on low confidence
            initial_prompt=(
                "Technical software interview answer. Terms may include Python, "
                "FastAPI, PostgreSQL, Kubernetes, Docker, AWS, microservices, REST, API."
            ),
        )
        text = " ".join(seg.text for seg in segments).strip()
        return text
    except Exception as exc:  # noqa: BLE001
        logger.warning("Whisper transcription failed: %s", exc)
        return None
    finally:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)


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
    if _get_whisper() is not None:
        return True
    try:
        import speech_recognition  # noqa: F401

        return True
    except ImportError:
        return False


def warm_up_stt() -> bool:
    """Eagerly load the Whisper model (so the first real transcription is fast)."""
    return _get_whisper() is not None


# --------------------------------------------------------------------------- #
# Text-to-speech
# --------------------------------------------------------------------------- #
def _tts_edge(text: str) -> tuple[bytes, str] | None:
    """High-quality neural TTS via edge-tts (subprocess — avoids async issues)."""
    try:
        import edge_tts  # noqa: F401
    except ImportError:
        return None
    voice = get_settings().tts_voice or "en-US-AriaNeural"
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "speech.mp3"
            subprocess.run(
                [sys.executable, "-m", "edge_tts",
                 "--voice", voice,
                 "--text", text,
                 "--write-media", str(out)],
                check=True, capture_output=True, timeout=30,
            )
            if out.exists() and out.stat().st_size > 0:
                # "audio/mpeg" is the canonical MP3 MIME; browsers reject "audio/mp3".
                return out.read_bytes(), "audio/mpeg"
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
        return buf.getvalue(), "audio/mpeg"
    except Exception as exc:  # noqa: BLE001
        logger.warning("gTTS failed: %s", exc)
        return None


def synthesize(text: str, max_chars: int = 800) -> tuple[bytes, str] | None:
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
