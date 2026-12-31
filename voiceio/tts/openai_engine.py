"""OpenAI-compatible HTTP TTS engine (local Qwen3-TTS server, Kokoro-FastAPI, OpenAI, etc.).

Calls ``POST <base_url>/audio/speech`` requesting ``response_format="wav"`` and
decodes the returned PCM WAV with stdlib ``wave`` — zero extra dependencies.
Loopback endpoints (``localhost`` / ``127.0.0.1`` / ``::1``) work with no API
key and stay strictly local.
"""
from __future__ import annotations

import io
import json
import logging
import threading
import urllib.error
import urllib.request
import wave

import numpy as np

from voiceio.backends import ProbeResult
from voiceio.llm_api import _is_local, env_api_key
from voiceio.tts.base import check

log = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "http://localhost:8880/v1"
_DEFAULT_MODEL = "qwen3-tts"
_DEFAULT_VOICE = "default"


def _wav_bytes_to_mono_int16(data: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to (mono int16 numpy array, sample_rate)."""
    with wave.open(io.BytesIO(data), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if not raw:
        return np.array([], dtype=np.int16), sr
    if sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16)
    elif sampwidth == 4:
        arr = (np.frombuffer(raw, dtype=np.int32) >> 16).astype(np.int16)
    elif sampwidth == 1:
        arr = ((np.frombuffer(raw, dtype=np.uint8).astype(np.int16) - 128) << 8)
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")
    if channels > 1:
        arr = arr.reshape(-1, channels).mean(axis=1).astype(np.int16)
    return arr.copy(), sr


class OpenAITTSEngine:
    """TTS via any OpenAI-compatible ``/v1/audio/speech`` endpoint."""

    name = "openai"

    def __init__(
        self,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout_secs: float = 30.0,
    ):
        self._base_url = (base_url or _DEFAULT_BASE_URL).rstrip("/")
        self._api_key = api_key
        self._model = model or _DEFAULT_MODEL
        self._timeout = timeout_secs

    def _resolve_key(self) -> str:
        if self._api_key:
            return self._api_key
        if _is_local(self._base_url):
            return "local"
        return env_api_key(self._base_url)

    def probe(self) -> ProbeResult:
        if not self._base_url:
            return ProbeResult(ok=False, reason="tts.base_url not configured")
        if not _is_local(self._base_url) and not self._resolve_key():
            return ProbeResult(
                ok=False,
                reason="remote tts.base_url requires tts.api_key (OPENAI_API_KEY is for api.openai.com only)",
            )
        return ProbeResult(ok=True)

    def synthesize(self, text: str, voice: str, speed: float,
                   stop: threading.Event | None = None) -> tuple[np.ndarray, int]:
        check(stop)   # one request, one reply: once sent, it runs to its end
        if not text or not text.strip():
            return np.array([], dtype=np.int16), 24000
        url = (
            self._base_url
            if self._base_url.endswith("/audio/speech")
            else f"{self._base_url}/audio/speech"
        )
        payload = {
            "model": self._model,
            "input": text,
            "voice": voice or _DEFAULT_VOICE,
            "response_format": "wav",
            "speed": float(speed) if speed > 0 else 1.0,
        }
        headers = {"Content-Type": "application/json"}
        key = self._resolve_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                wav_bytes = resp.read()
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"TTS HTTP {e.code} from {url}") from e
        return _wav_bytes_to_mono_int16(wav_bytes)

    def shutdown(self) -> None:
        pass
