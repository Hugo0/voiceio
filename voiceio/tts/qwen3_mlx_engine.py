"""Qwen3-TTS engine for Apple Silicon — natural, expressive speech on the Mac's GPU, via mlx-audio.

Two ways to choose the voice, both offline once the model is downloaded:

* ``voice`` names a recording (``.wav``, ``.flac``, ``.mp3``) with its exact words in a ``.txt`` file
  next to it: the Base model speaks in that voice.
* any other ``voice`` text describes one ("a calm British woman in her forties"): the
  VoiceDesign model invents it. Empty uses a warm, natural narrator. A description
  gives a slightly different speaker each time; save one result you like and use
  it as the recording to keep the same speaker.

The weights (1.7B, bf16, several GB per model, Apache 2.0) download on first use, and
speech is made at about real time on an M5, so this is never picked by "auto".
"""
from __future__ import annotations

import importlib.util
import logging
import platform
import sys
import threading
from pathlib import Path

import numpy as np

from voiceio.backends import ProbeResult
from voiceio.tts.base import check

log = logging.getLogger(__name__)

BASE_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16"
DESIGN_MODEL = "mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16"
# What was tested: a later upload under the same name is not taken unseen.
_REVISIONS = {
    BASE_MODEL: "a6eb4f68e4b056f1215157bb696209bc82a6db48",
    DESIGN_MODEL: "7d3824abff87e49756bb0f83fb5411de75d160c4",
}
DEFAULT_VOICE = (
    "A warm, natural woman in her mid-thirties with a soft, slightly low voice. Relaxed "
    "conversational pace, natural breaths and pauses, close-microphone studio recording.")
_HINT = "pip install 'python-voiceio[mlx]'"
_AUDIO = frozenset({".wav", ".flac", ".mp3"})
_LANGUAGES = {
    "en": "english", "es": "spanish", "de": "german", "fr": "french", "it": "italian",
    "pt": "portuguese", "ru": "russian", "zh": "chinese", "ja": "japanese", "ko": "korean",
}


def _language(code: str) -> str:
    code = (code or "").strip().lower()
    return _LANGUAGES.get(code.replace("_", "-").split("-", 1)[0], code or "auto")


def _recording(voice: str) -> Path | None:
    """The path `voice` names, or None when it is a description."""
    path = Path(voice).expanduser() if voice else None
    return path if path is not None and path.suffix.lower() in _AUDIO else None


class Qwen3MLXEngine:
    name = "qwen3-mlx"

    def __init__(self, model: str = "", language: str = ""):
        # [tts].model is shared by all engines: only a repo or folder of this family counts.
        self._model = model if "qwen3-tts" in model.lower() else ""
        self._language = _language(language)
        self._lock = threading.Lock()
        self._tts = None
        self._loaded = ""

    def probe(self) -> ProbeResult:
        if sys.platform != "darwin" or platform.machine() != "arm64":
            return ProbeResult(ok=False, reason="needs a Mac with Apple Silicon")
        if importlib.util.find_spec("mlx_audio") is None:
            return ProbeResult(ok=False, reason="mlx-audio missing", fix_hint=_HINT)
        return ProbeResult(ok=True)

    def _pick(self, default: str) -> str:
        """The configured model when it can do what this voice needs, else `default`."""
        def designs(name: str) -> bool:
            return "voicedesign" in name.lower()
        return self._model if self._model and designs(self._model) == designs(default) else default

    def _ensure(self, default: str) -> None:
        name = self._pick(default)
        if self._loaded == name:
            return
        from mlx_audio.tts.utils import load_model

        self._tts, self._loaded = None, ""   # free one model before loading the other
        log.info("TTS: loading %s (the first time downloads several GB)…", name)
        self._tts = load_model(name, revision=_REVISIONS.get(name))
        self._loaded = name

    def _request(self, voice: str) -> tuple[str, dict]:
        """(model to use, the arguments that carry the voice)."""
        path = _recording(voice)
        if path is None:
            return DESIGN_MODEL, {"instruct": voice or DEFAULT_VOICE}
        words = path.with_suffix(".txt")
        if not path.is_file():
            raise FileNotFoundError(f"Voice recording not found: {path}")
        if not words.is_file():
            raise FileNotFoundError(f"Write the recording's exact words in {words}")
        return BASE_MODEL, {"ref_audio": str(path),
                            "ref_text": words.read_text(encoding="utf-8").strip()}

    def synthesize(self, text: str, voice: str, speed: float,
                   stop: threading.Event | None = None) -> tuple[np.ndarray, int]:
        check(stop)
        if not text.strip():
            return np.zeros(0, np.int16), 24000
        if speed not in (0, 1.0):
            log.debug("TTS: qwen3-mlx has no speed control; describe the pace in the voice")
        model, args = self._request(voice.strip())
        with self._lock:
            check(stop)
            self._ensure(model)
            pieces, rate = [], 24000
            for piece in self._tts.generate(text=text.strip(), lang_code=self._language,
                                            stream=stop is not None, **args):
                check(stop)
                pieces.append(np.asarray(piece.audio, dtype=np.float32).reshape(-1))
                rate = int(piece.sample_rate)
            check(stop)
        audio = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
        return (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16), rate

    def shutdown(self) -> None:
        with self._lock:
            self._tts, self._loaded = None, ""
