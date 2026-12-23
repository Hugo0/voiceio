"""ZONOS3-Mini engine for Apple Silicon — quick, natural speech on the Mac's GPU, via mlx-audio.

``voice`` is one of the model's built-in names ("savannah", "jett", …) or a
recording (``.wav``, ``.flac``, ``.mp3``) to speak like; unlike qwen3-mlx, the
recording needs no transcript. Empty uses ``DEFAULT_VOICE``.

Each paragraph is read on its own, with a short rest after it. See docs/speech.md.

The weights (Apache 2.0) download on first use, so this is never picked by "auto".
"""
from __future__ import annotations

import importlib.util
import logging
import platform
import re
import sys
import threading
from pathlib import Path

import numpy as np

from voiceio.backends import ProbeResult
from voiceio.tts.base import check

log = logging.getLogger(__name__)

MODEL = "mlx-community/ZONOS3-Mini"
# What was tested: a later upload under the same name is not taken unseen.
_REVISIONS = {MODEL: "c3b1320037be83fdbe57586bd6678573de1789f4"}
DEFAULT_VOICE = "savannah"
RATE = 44100
# The model stops at about two minutes of audio per request, without an error:
# longer texts are read in parts that stay well below that.
MAX_CHARS = 600
_PAUSE = 0.25        # seconds between two parts of one paragraph
_PARAGRAPH = 0.55    # … and between two paragraphs
_HINT = "pip install 'python-voiceio[mlx]'"
_AUDIO = frozenset({".wav", ".flac", ".mp3"})


def _parts(text: str, limit: int = MAX_CHARS) -> list[str]:
    """One paragraph in parts of at most `limit` characters, cut after a sentence where possible."""
    parts: list[str] = []
    for sentence in re.split(r"(?<=[.!?…。！？])\s+", text.strip()):
        sentence = sentence.strip()
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 1, limit + 1)
            cut = cut if cut > 0 else limit
            parts.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if not sentence:
            continue
        if parts and len(parts[-1]) + 1 + len(sentence) <= limit:
            parts[-1] += " " + sentence
        else:
            parts.append(sentence)
    return parts


def _script(text: str) -> list[tuple[float, str]]:
    """What to read, each part with the seconds of silence before it."""
    script: list[tuple[float, str]] = []
    for paragraph in re.split(r"\n\s*\n", text):
        for n, part in enumerate(_parts(paragraph)):
            script.append((0.0 if not script else _PAUSE if n else _PARAGRAPH, part))
    return script


def _recording(voice: str) -> str | None:
    """The recording `voice` points at; None when it is a built-in name."""
    path = Path(voice).expanduser() if voice else None
    if path is None or path.suffix.lower() not in _AUDIO:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Voice recording not found: {path}")
    return str(path)


class Zonos3MLXEngine:
    name = "zonos3-mlx"

    def __init__(self, model: str = "", language: str = ""):
        # [tts].model is shared by all engines: only a repo or folder of this family counts.
        self._model = model if "zonos3" in model.lower() else MODEL
        self._language = (language or "").strip() or "en"
        self._lock = threading.Lock()
        self._tts = None

    def probe(self) -> ProbeResult:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            return ProbeResult(ok=False, reason="needs a Mac with Apple Silicon")
        if importlib.util.find_spec("mlx_audio") is None:
            return ProbeResult(ok=False, reason="mlx-audio missing", fix_hint=_HINT)
        if importlib.util.find_spec("mlx_audio.tts.models.zonos3") is None:
            return ProbeResult(ok=False, reason="mlx-audio is too old for ZONOS3",
                               fix_hint="pip install -U mlx-audio")
        return ProbeResult(ok=True)

    def _ensure(self) -> None:
        if self._tts is None:
            from mlx_audio.tts.utils import load_model

            log.info("TTS: loading %s (the first time downloads it)…", self._model)
            self._tts = load_model(self._model, revision=_REVISIONS.get(self._model))

    def _speaker(self, voice: str) -> dict:
        """The argument for a built-in voice."""
        names = {str(v).lower(): v for v in self._tts.voices}
        wanted = (voice or DEFAULT_VOICE).lower()
        if wanted not in names:
            raise ValueError(f"Unknown voice '{voice}'. Use a recording or one of: "
                             + ", ".join(sorted(names)))
        return {"voice": names[wanted]}

    def synthesize(self, text: str, voice: str, speed: float,
                   stop: threading.Event | None = None) -> tuple[np.ndarray, int]:
        check(stop)
        script = _script(text)
        if not script:
            return np.zeros(0, np.int16), RATE
        with self._lock:
            check(stop)
            recording = _recording(voice.strip())   # a wrong path fails before the download
            self._ensure()
            check(stop)
            speaker = {"ref_audio": recording} if recording else self._speaker(voice.strip())
            pieces, rate = [], RATE
            for rest, part in script:
                pieces.append(np.zeros(int(rate * rest), np.float32))
                for piece in self._tts.generate(text=part, speed=speed or 1.0,
                                                lang_code=self._language,
                                                stream=stop is not None, **speaker):
                    check(stop)
                    pieces.append(np.asarray(piece.audio, dtype=np.float32).reshape(-1))
                    rate = int(piece.sample_rate)
            check(stop)
        return (np.clip(np.concatenate(pieces), -1.0, 1.0) * 32767).astype(np.int16), rate

    def shutdown(self) -> None:
        with self._lock:
            self._tts = None
