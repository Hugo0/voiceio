"""The headless voiceio embedding: one loaded model, plus the personal layers.

This is the whole of the server's actual work — decoding audio, transcribing,
post-processing, synthesizing — with no HTTP in it, so it is testable and
reusable without standing up a socket. `voiceio.server.app` is a thin routing
layer over this class.

Everything here is blocking and serialized: one whisper worker, one utterance
at a time, and one synthesis at a time beside it. Callers run each on an
executor of its own, so an event loop stays free and speaking never delays
listening.
"""
from __future__ import annotations

import io
import logging
import re
import subprocess
import threading
import time
import wave
from collections.abc import Callable

import numpy as np

from voiceio.server.config import SAMPLE_RATE, ServerConfig

log = logging.getLogger("voiceio.server")

# ffmpeg is decode-only work; it should never outlast the audio by much.
FFMPEG_TIMEOUT = 60


class DecodeError(ValueError):
    """The supplied bytes are not audio we can decode."""


class AudioTooLong(ValueError):
    """Decoded fine, but longer than we are willing to transcribe."""


class TTSUnavailable(RuntimeError):
    """No text-to-speech engine could be selected."""


def resolve_device(configured: str) -> str:
    """Turn voiceio's "auto" into the device we actually got, for /health."""
    if configured and configured != "auto":
        return configured
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda"
    except Exception:  # noqa: BLE001 — probing must never block startup
        log.debug("CUDA probe failed", exc_info=True)
    return "cpu"


def decode_audio(data: bytes, max_secs: float | None = None) -> np.ndarray:
    """Any container/codec ffmpeg knows → float32 mono 16 kHz, via pipes only.

    stdin→stdout, no temp files: browser MediaRecorder blobs (webm/opus) are
    streamable, and ffmpeg demuxes them from a pipe fine. Stops soon after
    `max_secs`: hours of speech fit in a small upload, and not in the memory.
    """
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-vn", "-map", "0:a:0",
            "-f", "f32le", "-acodec", "pcm_f32le",
            "-ac", "1", "-ar", str(SAMPLE_RATE),
            *([] if max_secs is None else ["-t", f"{max_secs + 1:g}"]),
            "pipe:1",
        ],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=FFMPEG_TIMEOUT,
    )
    if proc.returncode != 0 or not proc.stdout:
        detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
        raise DecodeError(detail[-1] if detail else "ffmpeg produced no audio")
    return np.frombuffer(proc.stdout, dtype=np.float32)


def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    """int16 mono samples → a complete RIFF/WAVE file in memory."""
    if audio.dtype != np.int16:
        audio = np.clip(audio, -1.0, 1.0)
        audio = (audio * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    return buf.getvalue()


def sentences(text: str) -> list[str]:
    """`text` in pieces to speak one after another. A short one ("Dr.", "2.")
    stays with what follows it."""
    out: list[str] = []
    for part in re.split(r"(?<=[.!?…])\s+|\n+", text):
        if out and len(out[-1]) < 12:
            out[-1] += " " + part
        elif part.strip():
            out.append(part)
    return out


class ServerRuntime:
    """What a server adds around `core.Engine` (which does the dictation):
    config overrides from the environment, text-to-speech, health, and
    opt-in retention. One per process."""

    _commit_lock = threading.Lock()

    def __init__(self, cfg: ServerConfig | None = None) -> None:
        from voiceio import config as vio_config

        self.cfg = cfg or ServerConfig()
        self.started_at = time.time()

        # The owner's real config when present (model choice, language, and the
        # post-processing switches); stock defaults on a fresh server. The
        # server config overrides only what it was explicitly given.
        self.vio_cfg = vio_config.load()
        model_cfg = self.vio_cfg.model
        model_cfg.compute_type = self.cfg.compute_type or model_cfg.compute_type
        model_cfg.language = self.cfg.language or model_cfg.language
        if self.cfg.model not in ("", "auto"):
            model_cfg.name = self.cfg.model
        elif self.cfg.model or model_cfg.automatic:
            from voiceio.core.decoders.catalog import default_model
            model_cfg.name = default_model(model_cfg.language)      # of the server's language
        # "auto" stays "auto": only then does Whisper fall back to the CPU.
        model_cfg.device = self.cfg.device or model_cfg.device
        self.model_cfg = model_cfg

        model_cfg.cpu_threads = int(self.cfg.threads or 0) or model_cfg.cpu_threads
        self.threads = str(model_cfg.cpu_threads or "auto")

        from voiceio.core.engine import Engine

        t0 = time.monotonic()
        # Loads the model and runs a warmup decode before returning, so the
        # server is warm the moment it starts listening. The desktop's
        # vocabulary, corrections and prompt history apply here too; no voice
        # commands (no cursor), no cloud stages, no voice prefix (clients mark
        # text themselves).
        self.engine = Engine.from_config(
            self.vio_cfg, lanes=self.cfg.lanes, prefix=False, usage=not self.cfg.shared)
        self.load_secs = time.monotonic() - t0

        self._tts = None
        self._tts_probed = False
        self._tts_lock = threading.Lock()
        self._turn_voice = None
        self._turn_voice_loading: threading.Thread | None = None

        if self.cfg.shared:
            log.info("shared server: nothing said is kept or used for another request")
        elif self.vio_cfg.data.retain_audio:
            from voiceio import retention
            log.info("retaining dictations for `voiceio learn` ([data] retain_audio)")
            threading.Thread(target=retention.prune, args=(self.vio_cfg.data,),
                             daemon=True).start()

        log.info(
            "model=%s device=%s compute=%s threads=%s loaded in %.1fs "
            "(%d vocabulary terms, %d corrections)",
            model_cfg.name, self.device, model_cfg.compute_type, self.threads,
            self.load_secs,
            len(self.engine.vocabulary_terms), len(self.engine.corrections.list_all()),
        )

    @property
    def device(self) -> str:
        """What it decodes on, as far as anyone can tell."""
        if getattr(self.engine.decoder, "fell_back", False) is True:
            return "cpu"
        return resolve_device(self.model_cfg.device)

    @property
    def retains(self) -> bool:
        """What is said is kept, for `voiceio learn`."""
        return self.vio_cfg.data.retain_audio and not self.cfg.shared

    def commit(self, audio, text: str, raw: str, failed: bool = False) -> None:
        """After the reply: learn from the utterance (vocabulary usage, prompt
        history), and keep it for `voiceio learn` only if the server's owner
        opted in with `[data] retain_audio = true` — a server keeps no
        history otherwise. Tagged source="phone". `failed`: a decode failed,
        and words are missing.

        This is the only place where a request leaves anything behind, so a
        shared server stops here."""
        if not text or self.cfg.shared:
            return
        keep = self.vio_cfg.data.retain_audio
        try:
            duration = len(audio) / SAMPLE_RATE if audio is not None else 0.0
            with self._commit_lock:     # each route calls from a thread of its own
                self.engine.commit(text, raw=raw, duration=duration,
                                   audio=audio if keep else None, persist=keep,
                                   extra={"source": "phone", "model": self.model_cfg.name,
                                          **({"partial": True} if failed else {})})
        except Exception:  # noqa: BLE001 — never fail a request over it
            log.exception("could not commit dictation")

    # ── transcription ────────────────────────────────────────────────────
    def transcribe(self, data: bytes) -> dict:
        """Encoded audio bytes → transcript. Runs on the executor thread."""
        t0 = time.monotonic()
        audio = decode_audio(data, self.cfg.max_audio_secs)
        decode_ms = (time.monotonic() - t0) * 1000

        secs = len(audio) / SAMPLE_RATE
        if secs > self.cfg.max_audio_secs:
            raise AudioTooLong(
                f"audio is longer than the limit of {self.cfg.max_audio_secs:g} s"
            )
        if secs < 0.1:
            return {"text": "", "empty": True, "audio_secs": round(secs, 2),
                    "decode_ms": round(decode_ms)}

        t1 = time.monotonic()
        result = self.engine.transcribe(audio)
        whisper_ms = (time.monotonic() - t1) * 1000
        text, raw = result.text, result.raw
        if text:   # off the request path: the reply shouldn't wait on a WAV write
            threading.Thread(target=self.commit, args=(audio, text, raw), daemon=True).start()

        return {
            "text": text,
            "raw": raw,
            "empty": not text,
            "audio_secs": round(secs, 2),
            "decode_ms": round(decode_ms),
            "whisper_ms": round(whisper_ms),
        }

    # ── streaming ────────────────────────────────────────────────────────
    def new_streaming_session(self, on_interim=None, source=None, **options):
        """A `StreamingSession` wired to a push-fed audio source.

        Returns `(session, source, typer)`. The caller feeds PCM into `source`
        and ends with `session.stop(source.get_audio_so_far())`.
        """
        from voiceio.audio_source import PushAudioSource
        from voiceio.typers.collecting import CollectingTyper

        source = source or PushAudioSource(SAMPLE_RATE)
        typer = CollectingTyper()
        session = self.engine.session(source, typer, on_interim=on_interim, **options)
        return session, source, typer

    def new_vad(self):
        """A voice detector for one conversation, with no memory of another."""
        from voiceio.vad import load_vad
        return load_vad(self.vio_cfg.audio)

    def new_turn_voice(self):
        """What hears whether a turn has ended (turn_voice.py), for one turn.
        None until the model is there: the first call fetches and loads it on
        a thread of its own, and until then the text decides."""
        if self._turn_voice is not None:
            return self._turn_voice.stream()
        if self._turn_voice_loading is None or not self._turn_voice_loading.is_alive():
            self._turn_voice_loading = threading.Thread(target=self._load_turn_voice, daemon=True)
            self._turn_voice_loading.start()
        return None

    def _load_turn_voice(self) -> None:
        from voiceio.server.turn_voice import TurnVoice
        try:
            self._turn_voice = TurnVoice.fetch()
        except Exception as e:  # noqa: BLE001 — conversations work without it
            log.warning("no turn-end model, so the text decides when a turn ends: %s", e)

    # ── text to speech ───────────────────────────────────────────────────
    @property
    def tts(self):
        """The selected TTS engine, or None. Selected lazily and once: probing
        piper can hit the disk (and, the first time, the network for its voice
        model), which has no business happening during startup of a service
        whose main job is transcription."""
        if not self._tts_probed:
            with self._tts_lock:
                if not self._tts_probed:
                    from voiceio import tts as tts_pkg
                    from voiceio.config import TTSConfig

                    tts_cfg = TTSConfig(
                        engine=self.cfg.tts_engine or "auto",
                        voice=self.cfg.tts_voice,
                        speed=self.cfg.tts_speed,
                        model=self.cfg.tts_model,
                        language=self.model_cfg.language,
                    )
                    try:
                        self._tts = tts_pkg.select(
                            tts_cfg, allow_network=self.cfg.tts_allow_network)
                    except Exception:  # noqa: BLE001 — TTS is optional, never fatal
                        log.warning("TTS selection failed", exc_info=True)
                        self._tts = None
                    if self._tts is not None:
                        log.info("TTS engine: %s", self._tts.name)
                    self._tts_probed = True
        return self._tts

    def synthesize(self, text: str, voice: str = "", speed: float = 0.0,
                   stop: threading.Event | None = None) -> tuple[bytes, int, str]:
        """text → (WAV bytes, sample_rate, engine name). Raises
        `tts.base.SynthesisStopped` once `stop` is set, as soon as the engine
        allows. One call at a time, but beside a transcription is fine."""
        engine = self._tts_or_raise()
        audio, rate = engine.synthesize(
            text,
            voice or self.cfg.tts_voice,
            speed or self.cfg.tts_speed,
            stop=stop,
        )
        return wav_bytes(audio, rate), rate, engine.name

    def stream_speech(self, text: str, voice: str, speed: float,
                      on_audio: Callable[[np.ndarray, int, str], None],
                      stop: threading.Event | None = None) -> None:
        """`synthesize`, but each piece goes to `on_audio(int16 samples, rate,
        engine name)` as soon as it is made. An engine that can't hand over
        pieces gets the text a sentence at a time."""
        engine = self._tts_or_raise()
        how = (voice or self.cfg.tts_voice, speed or self.cfg.tts_speed)
        if getattr(engine, "streams", False):
            rest, rate = engine.synthesize(
                text, *how, stop=stop, on_audio=lambda a, r: on_audio(a, r, engine.name))
            on_audio(rest, rate, engine.name)
            return
        for sentence in sentences(text):
            audio, rate = engine.synthesize(sentence, *how, stop=stop)
            on_audio(audio, rate, engine.name)

    def _tts_or_raise(self):
        if self.tts is None:
            raise TTSUnavailable(
                "no TTS engine available (install piper-tts or espeak-ng)")
        return self.tts

    # ── introspection ────────────────────────────────────────────────────
    def health(self) -> dict:
        tts_name = None
        if self._tts_probed and self._tts is not None:
            tts_name = self._tts.name
        alive = self.engine.decoder.healthy()
        return {
            "ok": alive,
            "model": self.model_cfg.name,
            "device": self.device,
            "compute_type": self.model_cfg.compute_type,
            "language": self.model_cfg.language,
            "threads": self.threads,
            "worker_alive": alive,
            "load_secs": round(self.load_secs, 2),
            "vocabulary_terms": len(self.engine.vocabulary_terms),
            "corrections": len(self.engine.corrections.list_all()),
            "max_bytes": self.cfg.max_bytes,
            "max_audio_secs": self.cfg.max_audio_secs,
            # Added by the voiceio server module (the fields above are the
            # sidecar's historical contract and must not change shape).
            "uptime_secs": round(time.time() - self.started_at, 1),
            "sample_rate": SAMPLE_RATE,
            "tts_engine": tts_name,
            "tts_configured": self.cfg.tts_engine,
            "tts_allow_network": self.cfg.tts_allow_network,
            "voiceio_version": _version(),
            "max_queue": self.cfg.max_queue,    # null: no limit
            "shared": self.cfg.shared,
            "turn_voice": self._turn_voice is not None,     # loaded by the first conversation
        }

    def shutdown(self) -> None:
        self.engine.close()
        if self._tts is not None:
            try:
                self._tts.shutdown()
            except Exception:  # noqa: BLE001
                log.debug("TTS shutdown failed", exc_info=True)


def _version() -> str:
    try:
        import voiceio

        return voiceio.__version__
    except Exception:  # noqa: BLE001
        return "unknown"
