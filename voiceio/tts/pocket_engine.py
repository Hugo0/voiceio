"""Kyutai Pocket TTS engine — 109M neural offline CPU TTS with voice cloning.

Runs completely offline on CPU (~2x real-time on a laptop CPU, 24 kHz audio)
and supports both stock Kyutai Pocket TTS weights and merged single-speaker
fine-tuned ``.safetensors`` checkpoints produced by ``voiceio.learn.pocket_tts``.

Heavy dependencies (``pocket_tts``, ``torch``) are imported lazily so base and
headless server installs stay lightweight.
"""
from __future__ import annotations

import inspect
import logging
import threading
from pathlib import Path

import numpy as np

from voiceio.backends import ProbeResult
from voiceio.tts.base import OnAudio, check

log = logging.getLogger(__name__)

_DEFAULT_LANGUAGE = "english"
_DEFAULT_VOICE = "alba"
_INSTALL_HINT = "pip install pocket-tts"

# Map common ISO-639-1 codes (matching voiceio's [model] / [tts] language field)
# to Pocket TTS config names.
_LANG_MAP = {
    "en": "english",
    "fr": "french",
    "de": "german",
    "es": "spanish",
    "it": "italian",
    "pt": "portuguese",
    "nl": "dutch",
}


def _normalize_language(language: str) -> str:
    raw = (language or "").strip().lower()
    if not raw or raw == "auto":
        return _DEFAULT_LANGUAGE
    if raw in _LANG_MAP:
        return _LANG_MAP[raw]
    base = raw.split("-", 1)[0].split("_", 1)[0]
    if base in _LANG_MAP and raw not in _LANG_MAP.values():
        return _LANG_MAP[base]
    return raw


_POCKET_LANG_PREFIXES = tuple(_LANG_MAP.values())


def _is_pocket_preset(value: str) -> bool:
    """Return True if value looks like a Pocket TTS language/model preset name."""
    low = (value or "").strip().lower()
    return any(low == lang or low.startswith(f"{lang}_") for lang in _POCKET_LANG_PREFIXES)


def _is_explicit_path(value: str) -> bool:
    if not value:
        return False
    p = Path(value).expanduser()
    return (
        p.suffix.lower() in {".safetensors", ".pt", ".yaml", ".yml", ".wav", ".flac", ".ogg", ".mp3"}
        or "/" in value
        or "\\" in value
    )


def _discover_sidecar_voice(model_path: Path) -> Path | None:
    """Find a sibling reference WAV/safetensors next to a custom model checkpoint."""
    stem = model_path.stem
    candidates = [
        model_path.with_name(f"{stem}_voice.safetensors"),
        model_path.with_name(f"{stem}_ref.wav"),
        model_path.with_name(f"{stem}.ref.wav"),
        model_path.with_name("ref.wav"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _can_stop(model) -> bool:
    """pocket-tts takes a stop event from 3.2 on."""
    try:
        return "stop" in inspect.signature(model.generate_audio_stream).parameters
    except (AttributeError, TypeError, ValueError):
        return False


def _samples(audio) -> np.ndarray:
    """A torch tensor (or an array) → flat float32 samples."""
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().float().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def _pcm16(samples: np.ndarray) -> np.ndarray:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)


class PocketTTSEngine:
    """Local CPU TTS engine backed by Kyutai Pocket TTS (109M FlowLM + Mimi)."""

    name = "pocket"
    streams = True

    def __init__(
        self,
        model: str = "",
        language: str = "",
        *,
        quantize: bool = False,
        threads: int | None = None,
    ):
        self._model_spec = (model or "").strip()
        self._language = _normalize_language(language)
        self._quantize = quantize
        self._threads = threads
        self._lock = threading.Lock()
        self._tts = None
        self._sample_rate = 24000
        self._voice_cache: dict[str, object] = {}

    def probe(self) -> ProbeResult:
        """Check that pocket-tts is importable and any custom model path exists."""
        try:
            from pocket_tts import TTSModel  # noqa: F401
        except ImportError as e:
            return ProbeResult(
                ok=False,
                reason=f"pocket-tts missing: {e}",
                fix_hint=_INSTALL_HINT,
            )

        if self._model_spec and _is_explicit_path(self._model_spec):
            model_path = Path(self._model_spec).expanduser()
            if not model_path.is_file():
                return ProbeResult(
                    ok=False,
                    reason=f"Custom Pocket TTS model not found: {model_path}",
                )

        return ProbeResult(ok=True)

    def _load_custom_safetensors(self, weights_path: Path):
        from pocket_tts import TTSModel
        from pocket_tts.default_parameters import (
            DEFAULT_NOISE_CLAMP,
            DEFAULT_SAMPLER_DECODE_STEPS,
        )
        from pocket_tts.utils.config import CONFIGS_DIR, load_config

        cfg_file = CONFIGS_DIR / f"{self._language}.yaml"
        if not cfg_file.is_file():
            cfg_file = CONFIGS_DIR / f"{_DEFAULT_LANGUAGE}.yaml"
        model_config = load_config(str(cfg_file))
        model_config.weights_path = str(weights_path)
        model_config.weights_path_without_voice_cloning = None

        tts = TTSModel._from_pydantic_config_with_weights(
            model_config,
            temp=model_config.default_temperature,
            sampler_decode_steps=DEFAULT_SAMPLER_DECODE_STEPS,
            noise_clamp=DEFAULT_NOISE_CLAMP,
            eos_threshold=model_config.default_eos_threshold,
            origin=cfg_file,
        )
        tts.has_custom_weights = True
        # Stock Pocket TTS estimates 3.0 tokens/sec, which truncates naturally
        # slower custom voices before EOS on longer sentences.
        tts._TOKENS_PER_SECOND_ESTIMATE = 2.0
        tts._GEN_SECONDS_PADDING = 3.5
        if self._quantize:
            from pocket_tts.quantization import RECOMMENDED_CONFIG, apply_dynamic_int8
            apply_dynamic_int8(tts.flow_lm, RECOMMENDED_CONFIG)
        return tts

    def _ensure_model(self) -> None:
        if self._tts is not None:
            return
        import torch
        from pocket_tts import TTSModel

        if self._threads is not None and self._threads > 0:
            torch.set_num_threads(self._threads)

        if not self._model_spec:
            log.info("TTS: loading Pocket TTS (%s)…", self._language)
            self._tts = TTSModel.load_model(
                language=self._language,
                quantize=self._quantize,
            )
        else:
            p = Path(self._model_spec).expanduser()
            suffix = p.suffix.lower()
            if suffix == ".safetensors":
                if not p.is_file():
                    raise FileNotFoundError(f"Pocket TTS weights not found: {p}")
                log.info("TTS: loading custom Pocket TTS weights '%s'…", p.name)
                self._tts = self._load_custom_safetensors(p)
            elif suffix == ".pt":
                if not p.is_file():
                    raise FileNotFoundError(f"Pocket TTS checkpoint not found: {p}")
                log.info("TTS: loading Pocket TTS checkpoint '%s'…", p.name)
                self._tts = TTSModel.load_model(
                    language=self._language,
                    checkpoint=p,
                    quantize=self._quantize,
                )
                self._tts._TOKENS_PER_SECOND_ESTIMATE = 2.0
                self._tts._GEN_SECONDS_PADDING = 3.5
            elif suffix in {".yaml", ".yml"}:
                if not p.is_file():
                    raise FileNotFoundError(f"Pocket TTS config not found: {p}")
                log.info("TTS: loading Pocket TTS config '%s'…", p.name)
                self._tts = TTSModel.load_model(
                    config=p,
                    quantize=self._quantize,
                )
            elif _is_pocket_preset(self._model_spec):
                log.info("TTS: loading Pocket TTS preset '%s'…", self._model_spec)
                self._tts = TTSModel.load_model(
                    language=self._model_spec,
                    quantize=self._quantize,
                )
            else:
                # [tts].model is shared across engines (e.g. a Piper voice name like
                # "en_US-lessac-medium" or an OpenAI model id); ignore foreign names
                # and fall back to the configured language.
                log.debug(
                    "TTS: ignoring non-pocket tts.model '%s', using language '%s'",
                    self._model_spec,
                    self._language,
                )
                self._tts = TTSModel.load_model(
                    language=self._language,
                    quantize=self._quantize,
                )

        self._sample_rate = int(getattr(self._tts, "sample_rate", 24000))
        log.info("TTS: Pocket TTS ready (sr=%d)", self._sample_rate)

    def _resolve_voice_source(self, voice: str) -> str | Path:
        raw = (voice or "").strip()
        if raw:
            if _is_explicit_path(raw) or Path(raw).expanduser().is_file():
                p = Path(raw).expanduser()
                if not p.is_file():
                    raise FileNotFoundError(f"Pocket TTS voice file not found: {p}")
                return p
            return raw

        # No voice configured: check for a sidecar ref next to a custom model first.
        if self._model_spec and _is_explicit_path(self._model_spec):
            sidecar = _discover_sidecar_voice(Path(self._model_spec).expanduser())
            if sidecar is not None:
                return sidecar
        return _DEFAULT_VOICE

    def _get_voice_state(self, voice: str):
        source = self._resolve_voice_source(voice)
        key = str(source)
        cached = self._voice_cache.get(key)
        if cached is not None:
            return cached
        log.info("TTS: encoding Pocket TTS voice prompt '%s'…", Path(key).name if isinstance(source, Path) else key)
        state = self._tts.get_state_for_audio_prompt(source)
        # Keep the cache bounded if a caller switches voices repeatedly.
        if len(self._voice_cache) >= 4:
            self._voice_cache.clear()
        self._voice_cache[key] = state
        return state

    def synthesize(self, text: str, voice: str, speed: float,
                   stop: threading.Event | None = None,
                   on_audio: OnAudio | None = None) -> tuple[np.ndarray, int]:
        if not text or not text.strip():
            return np.array([], dtype=np.int16), self._sample_rate

        with self._lock:
            check(stop)
            self._ensure_model()
            voice_state = self._get_voice_state(voice)
            if stop is not None and _can_stop(self._tts):
                # To its own end, never a `break`: the model works on threads
                # of its own, and must be idle before the lock is released.
                # So an on_audio that raises (nobody listens) must wait too.
                pieces, failed = [], None
                for piece in self._tts.generate_audio_stream(
                        voice_state, text.strip(), copy_state=True, stop=stop):
                    if on_audio is None:
                        pieces.append(_samples(piece))
                    elif failed is None:
                        try:
                            on_audio(_pcm16(_samples(piece)), self._sample_rate)
                        except Exception as e:  # noqa: BLE001 — raised below
                            failed = e
                            stop.set()
                if failed is not None:
                    raise failed
                check(stop)
                samples = np.concatenate(pieces) if pieces else np.zeros(0, np.float32)
            else:
                samples = _samples(self._tts.generate_audio(
                    voice_state,
                    text.strip(),
                    copy_state=True,
                ))

        if samples.size == 0:
            return np.array([], dtype=np.int16), self._sample_rate
        return _pcm16(samples), self._sample_rate

    def shutdown(self) -> None:
        with self._lock:
            self._voice_cache.clear()
            self._tts = None
