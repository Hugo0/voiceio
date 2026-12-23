"""Supertonic 3 TTS engine — neural, offline, 31 languages, via sherpa-onnx.

Faster than real time on a laptop CPU (RTF ~0.5 at 2 threads) in ~300 MB,
where Kokoro and Pocket TTS ran slower than real time on the same box. It
renders a whole sentence before playing, so the first audio comes after
~2 s: worth it for reading text aloud, not for snappy one-word replies, which
is why Piper stays first in the auto chain. Weights are OpenRAIL-M.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path

import numpy as np

from voiceio.backends import ProbeResult
from voiceio.core.decoders.catalog import HubFiles
from voiceio.tts.base import check

log = logging.getLogger(__name__)

MODEL = "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
_URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/{MODEL}.tar.bz2"
_SHA256 = "82fa96f91c4ef8abaae3a14a3f4153facf88bed821d1f7331cec2700f432c427"
_SIZE_MB = 129
_HUB = HubFiles(
    f"csukuangfj2/{MODEL}", "cca5a0e6c96e1d2c720986bf7e75fcc81dee3ae4",
    (("duration_predictor.int8.onnx",
      "c3eb91414d5ff8a7a239b7fe9e34e7e2bf8a8140d8375ffb14718b1c639325db", 3700147),
     ("text_encoder.int8.onnx",
      "c7befd5ea8c3119769e8a6c1486c4edc6a3bc8365c67621c881bbb774b9902ff", 36416150),
     ("vector_estimator.int8.onnx",
      "20cd86fa5c6effedfda0e7cffe5b0569ca401c440a0c3a1d72bf39286c0db3fd", 78400833),
     ("vocoder.int8.onnx",
      "e923d60f53f95eb1ce235f1dc33ec56d9c057823c96fa6f8acf98f32b0da6152", 25991073),
     ("tts.json", "42078d3aef1cd43ab43021f3c54f47d2d75ceb4e75f627f118890128b06a0d09", 8253),
     ("unicode_indexer.bin",
      "8402ca48e5189a8950138580b0fff64db6f072f24ac07cd54ba8b2fbb9883b30", 262144),
     ("voice.bin", "67d5209b0ee8ce6c74105ffbe12fe6a7628aea3b4ba2fcb308a4a67938a93ce8", 517168),
     ("LICENSE", "0dfe0d0ba84416fe3879d9a34f4909d8d0137c78d1e95834177b0414ac096fa2", 1070)))
_STEMS = ("duration_predictor", "text_encoder", "vector_estimator", "vocoder")
_FILES = ("tts.json", "unicode_indexer.bin", "voice.bin")
_HINT = "pip install 'python-voiceio[sherpa]'"


def _complete(path: Path) -> bool:
    return all((path / f).is_file() for f in _FILES) and all(
        any(path.glob(f"{stem}*.onnx")) for stem in _STEMS)


def _onnx(path: Path, stem: str) -> str:
    return str(sorted(path.glob(f"{stem}*.onnx"))[0])


class SupertonicEngine:
    name = "supertonic"

    def __init__(self, language: str = "", threads: int = 2):
        # "auto" can't name a language to read in; English is the safe reading.
        self._language = language if language not in ("", "auto") else "en"
        self._threads = threads
        self._tts = None  # lazy: the first synthesize() loads (and maybe fetches)

    def probe(self) -> ProbeResult:
        try:
            import sherpa_onnx
        except ImportError as e:
            return ProbeResult(ok=False, reason=f"sherpa-onnx missing: {e}", fix_hint=_HINT)
        if not hasattr(sherpa_onnx, "OfflineTtsSupertonicModelConfig"):
            return ProbeResult(ok=False, reason="this sherpa-onnx has no Supertonic support",
                               fix_hint=_HINT)
        return ProbeResult(ok=True)

    def _ensure(self) -> None:
        if self._tts is not None:
            return
        import sherpa_onnx as so

        from voiceio.core.decoders import fetch
        path = fetch.download_archive(
            MODEL, _URL, _SHA256, _SIZE_MB, _complete,
            what=", ".join((*_STEMS, *_FILES)), hub=_HUB)
        model = so.OfflineTtsModelConfig(num_threads=self._threads, provider="cpu")
        model.supertonic = so.OfflineTtsSupertonicModelConfig(
            duration_predictor=_onnx(path, "duration_predictor"),
            text_encoder=_onnx(path, "text_encoder"),
            vector_estimator=_onnx(path, "vector_estimator"),
            vocoder=_onnx(path, "vocoder"),
            tts_json=str(path / "tts.json"),
            unicode_indexer=str(path / "unicode_indexer.bin"),
            voice_style=str(path / "voice.bin"))
        log.info("TTS: loading Supertonic 3 (%s)…", self._language)
        self._tts = so.OfflineTts(so.OfflineTtsConfig(model=model, max_num_sentences=1))

    def synthesize(self, text: str, voice: str, speed: float,
                   stop: threading.Event | None = None) -> tuple[np.ndarray, int]:
        import sherpa_onnx as so

        check(stop)
        self._ensure()
        gen = so.GenerationConfig()
        gen.sid = int(voice) if voice.isdigit() else 0
        gen.speed = speed if speed > 0 else 1.0
        gen.extra = {"lang": self._language}
        if stop is None:
            out = self._tts.generate(text, gen)
        else:   # asked after every piece (up to 300 characters): 1 goes on, 0 ends
            out = self._tts.generate(text, gen, lambda *_: 0 if stop.is_set() else 1)
            check(stop)
        samples = np.asarray(out.samples, dtype=np.float32)
        return (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16), out.sample_rate

    def shutdown(self) -> None:
        self._tts = None
