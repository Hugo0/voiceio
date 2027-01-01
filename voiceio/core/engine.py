"""The dictation engine: one decoder plus the user's personalization.

Every front end composes this rather than wiring decoder, vocabulary,
corrections and pipeline itself: the desktop daemon (microphone → typer), the
server (socket → JSON), evaluation and the learning loop (files → metrics).
That is what keeps them from drifting apart — the phone path once ran with no
vocabulary, no corrections and no prompt while the desktop had all three.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from voiceio.config import refresh_polish
from voiceio.core.decoders.base import Bias, Decoder

if TYPE_CHECKING:
    from voiceio.audio_source import AudioSource
    from voiceio.commands import CommandProcessor
    from voiceio.config import Config
    from voiceio.core.bias import BiasProvider
    from voiceio.core.pipeline import Pipeline
    from voiceio.corrections import CorrectionDict
    from voiceio.llm import LLMProcessor
    from voiceio.postcorrect import PostCorrector
    from voiceio.streaming import StreamingSession
    from voiceio.style import Profile
    from voiceio.typers.base import TyperBackend

log = logging.getLogger(__name__)


@dataclass
class Transcript:
    text: str                       # after the pipeline
    raw: str                        # decoder output
    segments: tuple[dict, ...] = ()
    latency: dict = field(default_factory=dict)
    abort: bool = False             # a voice command discarded the utterance


class Engine:
    def __init__(
        self,
        cfg: Config,
        decoder: Decoder,
        *,
        pipeline: Pipeline,
        bias: BiasProvider,
        corrections: CorrectionDict,
        prefix: str = "",
        postcorrect: PostCorrector | None = None,
        llm: LLMProcessor | None = None,
    ):
        self.cfg = cfg
        self.decoder = decoder
        self.pipeline = pipeline
        self.corrections = corrections
        self._bias = bias
        self._prefix = prefix
        self._postcorrect = postcorrect
        self._llm = llm
        # Held across one final pass's post-processing, with that
        # recording's context set (see final_pass).
        self._final_lock = threading.Lock()
        self._may_use_model: Callable[[], bool] = lambda: True
        # Builds the pipeline anew after the polish level changed, or for one app.
        self._build_pipeline: Callable[..., Pipeline] | None = None

    @classmethod
    def from_config(
        cls,
        cfg: Config,
        *,
        decoder: Decoder | None = None,
        lanes: int | None = None,
        commands: CommandProcessor | None = None,
        postcorrect: PostCorrector | None = None,
        llm: LLMProcessor | None = None,
        prefix: bool = True,
        usage: bool = True,
    ) -> Engine:
        """Load the configured model (unless `decoder` is given) and the
        user's vocabulary, corrections and pipeline. Front ends decide which
        cursor-bound (commands) or cloud (postcorrect, llm) stages they want.
        `usage=False`: no vocabulary usage statistics, neither read nor kept."""
        from voiceio.core.bias import BiasProvider
        from voiceio.core.decoders import build_decoder
        from voiceio.core.pipeline import Pipeline
        from voiceio.corrections import CorrectionDict
        from voiceio.prompt import PromptBuilder
        from voiceio.vocabulary import VocabularyLoader

        corrections = CorrectionDict()
        vocabulary = VocabularyLoader(cfg.model, usage=usage)
        bias = BiasProvider(
            vocabulary, corrections, PromptBuilder(),
            language=cfg.model.language,
        )
        def build_pipeline(profile: Profile | None = None) -> Pipeline:
            return Pipeline.from_config(
                cfg, corrections=corrections, vocabulary=vocabulary, commands=commands,
                postcorrect=postcorrect, llm=llm, prefix=prefix, profile=profile,
                may_use_model=lambda: engine._may_use_model(),
            )

        if decoder is None:
            decoder = build_decoder(cfg.model, lanes=lanes)
        engine = cls(cfg, decoder, pipeline=build_pipeline(), bias=bias, corrections=corrections,
                     prefix=cfg.output.voice_input_prefix if prefix else "",
                     postcorrect=postcorrect, llm=llm)
        engine._build_pipeline = build_pipeline
        return engine

    # ── personalization ──────────────────────────────────────────────────
    @property
    def vocabulary_terms(self) -> list[str]:
        return self._bias.vocabulary.get_all()

    def recent(self, n: int = 3) -> list[str]:
        return self._bias.recent(n)

    def bias(self, screen_terms: Sequence[str] = ()) -> Bias:
        """Biasing for the next recording/request. Corrections, vocabulary and
        the polish level are mtime-cached, so edits apply without a restart
        (a session under way keeps its pipeline). `screen_terms` (from
        `screen_terms()`) take a small share of the hotword budget."""
        if self._build_pipeline is not None and refresh_polish(self.cfg):
            self.pipeline = self._build_pipeline()
        self.corrections.load()
        return self._bias.bias_for(self.decoder.capabilities, screen_terms)

    def pipeline_for(self, profile: Profile) -> Pipeline:
        """The pipeline for text that goes to an app with a style of its own."""
        return self._build_pipeline(profile) if self._build_pipeline is not None else self.pipeline

    def screen_terms(self, texts: Sequence[str]) -> list[str]:
        """On-screen terms worth biasing this dictation toward (see
        context_terms), minus what the hotwords already carry."""
        return self._bias.screen_terms(texts, self.decoder.capabilities)

    def record_usage(self, text: str, *, private: bool = False) -> None:
        """Feed a committed utterance back: prompt history + vocab usage."""
        self._bias.record_usage(text, private=private)

    def prepare_final(self, title: str | None = None) -> None:
        """Freshest context for LLM post-processing on the coming final: the
        window title and the latest transcripts and vocabulary.

        The FULL vocabulary, not the hotwords string: the decoder can only be
        biased with ~35 terms, but this is an LLM with no 448-token budget. The
        long tail that can never fit in hotwords gets its only chance here."""
        if self._postcorrect is None and self._llm is None:
            return
        vocab = ", ".join(self.vocabulary_terms)
        recent = self.recent(3)
        spellings = self.corrections.vocabulary_terms() if self.corrections is not None else []
        if self._postcorrect is not None:
            self._postcorrect.set_context(vocabulary=vocab, recent=recent, title=title, spellings=spellings)
        if self._llm is not None and hasattr(self._llm, "set_context"):
            self._llm.set_context(vocabulary=vocab, recent=recent, title=title, spellings=spellings)

    @contextlib.contextmanager
    def final_pass(self, title: str | None = None, may_use_model: Callable[[], bool] = lambda: True):
        """One recording's final post-processing, with ITS context.
        `may_use_model` is asked right before a model would get the text.

        The post-correctors keep their context as state; two finals that
        overlap (a slow decode, a newer recording stopped meanwhile) would
        otherwise run with whichever context was set last. Holds a lock
        from setting the context to the end of the block. A context that
        cannot be built (a vocabulary file that fails to load) costs the
        context, never the dictation."""
        with self._final_lock:
            try:
                self.prepare_final(title=title)
            except Exception:
                log.exception("Final post-processing context unavailable")
            self._may_use_model = may_use_model
            try:
                yield
            finally:
                self._may_use_model = lambda: True

    # ── transcription ────────────────────────────────────────────────────
    def transcribe(self, audio: np.ndarray, *, bias: Bias | None = None,
                   pipeline: Pipeline | None = None) -> Transcript:
        """One-shot: decode (final quality) and run the pipeline. Raises
        DecodeError if the decode fails — never returns lost audio as ""."""
        t0 = time.monotonic()
        result = self.decoder.decode(audio, final=True, bias=bias or self.bias())
        latency = {
            "audio_secs": round(len(audio) / 16000, 2),
            "transcribe": round(time.monotonic() - t0, 3),
        }
        if not result.text:
            return Transcript("", "", result.segments, latency)
        t1 = time.monotonic()
        processed = (pipeline or self.pipeline)(result.text, final=True)
        latency["pipeline"] = round(time.monotonic() - t1, 3)
        if "postcorrect" in processed.timings:
            latency["postcorrect"] = processed.timings["postcorrect"]
        return Transcript(processed.text, result.text, result.segments, latency,
                          abort=processed.abort)

    def commit(
        self,
        text: str,
        *,
        raw: str,
        duration: float,
        segments=(),
        audio: np.ndarray | None = None,
        extra: dict | None = None,
        persist: bool = True,
        private: bool | None = None,
    ) -> str:
        """What every front end does with a finished utterance: learn from it
        (prompt history, vocabulary usage) and, if `persist`, keep it — the
        history row, plus `audio` when given. Returns the text as stored: the
        voice prefix is presentation for the target app, not dictated content.
        A `private` one (by default what the level "raw" wrote) is never shown
        to a model as recent context.
        """
        stored = text
        if self._prefix and stored.startswith(self._prefix):
            stored = stored[len(self._prefix):].lstrip()
        if not stored:
            return stored
        self.record_usage(stored, private=self.pipeline.raw if private is None else private)
        if persist:
            from voiceio import history, retention
            extra = dict(extra or {})
            if audio is not None:
                extra["audio"] = retention.save_audio(audio, time.time(), self.cfg.data)
            history.append(stored, raw=raw, segments=list(segments) or None,
                           duration=round(duration, 2), extra=extra, cfg=self.cfg.history)
        return stored

    def session(
        self,
        source: AudioSource,
        typer: TyperBackend,
        *,
        bias: Bias | None = None,
        generation: int = 0,
        on_interim: Callable[[str], None] | None = None,
        on_typer_broken: Callable[[], None] | None = None,
        **options,
    ) -> StreamingSession:
        """A streaming session reading `source` and writing to `typer`
        (`options`: StreamingSession's own, for the server's conversation)."""
        from voiceio.streaming import StreamingSession
        return StreamingSession(
            self.decoder, typer, source,
            generation=generation,
            pipeline=self.pipeline,
            on_interim=on_interim,
            on_typer_broken=on_typer_broken,
            freeze_secs=self.cfg.output.streaming_freeze_secs,
            type_live=self.cfg.output.type_live,
            bias=bias or self.bias(),
            **options,
        )

    def close(self) -> None:
        self.decoder.close()
