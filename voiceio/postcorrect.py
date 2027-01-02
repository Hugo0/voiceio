"""Constrained LLM post-correction of final transcripts.

A final-pass-only rewrite that fixes misrecognized words (wrong proper nouns,
homophones, garbled technical terms) without rephrasing. Uses the cloud
OpenAI-compatible client in ``llm_api`` (configured in [cloud]) — never
local Ollama, which is too weak for this task.

Every rewrite is guarded (`guard.py`). On any failure, timeout, empty response
or refused rewrite, the original text is returned unchanged.
"""
from __future__ import annotations

import dataclasses
import difflib
import logging
import threading
import time
from collections.abc import Iterable

from voiceio import guard
from voiceio.config import CloudConfig, Config
from voiceio.llm_api import correction_model
from voiceio.llm_prompts import (
    PROMPT_CLEAN,
    PROMPT_FIX,
    PromptResolver,
    build_user_message,
    strip_wrapping,
)

log = logging.getLogger(__name__)

_SYSTEM_PROMPT = PROMPT_FIX
_SYSTEM_PROMPT_CLEAN = PROMPT_CLEAN
_MAX_RECENT = 3
_strip_wrapping = strip_wrapping


def _changed_words(a: str, b: str) -> list[str]:
    """Compact list of 'old→new' word changes for logging."""
    aw, bw = a.split(), b.split()
    changes: list[str] = []
    sm = difflib.SequenceMatcher(a=aw, b=bw)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        old = " ".join(aw[i1:i2]) or "∅"
        new = " ".join(bw[j1:j2]) or "∅"
        changes.append(f"{old}→{new}")
    return changes


class PostCorrector:
    """Final-pass LLM corrector with mandatory sanity guards."""

    def __init__(self, cfg: Config):
        self._cfg = cfg
        self._pc = cfg.postcorrect
        self._remove_disfluencies = cfg.output.remove_disfluencies
        self._prompts = PromptResolver(
            mode=cfg.postcorrect.mode,
            prompt=cfg.postcorrect.prompt,
            prompt_file=cfg.postcorrect.prompt_file,
            default_mode="clean" if cfg.output.remove_disfluencies else "fix",
        )
        # API key / base_url come from [cloud].
        self._cloud = cfg.cloud
        self.model = correction_model(cfg.cloud, cfg.postcorrect.model)
        self._available: bool | None = None
        # Wall-clock seconds of the most recent LLM call (latency metrics).
        self.last_secs: float | None = None
        # Per-recording context, set by the app before each utterance.
        self._vocabulary = ""
        self._spellings: list[str] = []     # what the user's corrections write
        self._recent: list[str] = []
        self._context: str | None = None
        # Context and mode actually sent with the in-progress correct() call.
        self._effective_ctx: str | None = None
        self._effective_mode: str = self._prompts.resolve().mode
        # A worker abandoned at the deadline may block indefinitely on a hung
        # endpoint; cap leakage at one thread/socket by skipping new calls
        # while it is still alive.
        self._abandoned: threading.Thread | None = None

    # ── availability ────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """True when enabled and a local endpoint or API key resolves."""
        if not self._pc.enabled:
            return False
        if self._available is None:
            from voiceio.llm_api import _is_local, resolve_api_key
            self._available = (
                _is_local(self._cloud.base_url)
                or bool(resolve_api_key(self._cloud))
            )
            if not self._available:
                log.debug("PostCorrector disabled: no API key resolved")
        return self._available

    def describe_mode(self) -> str:
        """Short label for doctor/logs (e.g. 'ramble', 'custom (prompt.txt)')."""
        return self._prompts.describe()

    # ── context ─────────────────────────────────────────────────────────

    def set_context(
        self, vocabulary: str = "", recent: list[str] | None = None,
        title: str | None = None, spellings: Iterable[str] = (),
    ) -> None:
        """Set the context used for the next correction(s)."""
        self._vocabulary = vocabulary or ""
        self._spellings = list(spellings)
        self._recent = list(recent or [])
        self._context = title

    # ── correction ──────────────────────────────────────────────────────

    def _client_cfg(self) -> CloudConfig:
        """[cloud] settings carrying the postcorrect model + timeout."""
        return dataclasses.replace(
            self._cloud,
            model=self.model,
            timeout_secs=self._pc.timeout_secs,
        )

    def _build_user_message(self, text: str, vocabulary: str, recent, context) -> str:
        return build_user_message(
            text, vocabulary=vocabulary, recent=recent, context=context,
            max_recent=_MAX_RECENT, always_label=True,
        )

    def _record(self, before: str, after: str | None, outcome: str) -> None:
        """Persist one LLM attempt (before/after/outcome) as training data.

        Pairs land in postcorrect_pairs.jsonl — unlike the rotating log they
        survive, so accepted AND rejected corrections stay available for
        tuning guards or training a local corrector later.
        """
        if not self._cfg.data.capture_intermediates:
            return
        from voiceio import retention
        from voiceio.config import POSTCORRECT_PAIRS_PATH
        retention.append_jsonl(POSTCORRECT_PAIRS_PATH, {
            "ts": time.time(),
            "before": before,
            "after": after,
            "outcome": outcome,
            "secs": round(self.last_secs, 3) if self.last_secs is not None else None,
            "model": self.model,
            "mode": self._effective_mode,
            "context": self._effective_ctx,
        })

    def edit(self, text: str, *, level: str, tone: str, language: str) -> str:
        """The model stage of a polish level (see core.pipeline.Editor)."""
        return self.correct(text, level=level, tone=tone)

    def correct(
        self, text: str, *, vocabulary: str = "",
        recent: list[str] | None = None, context: str | None = None,
        level: str = "", tone: str = "",
    ) -> str:
        """Return a corrected transcript, or the original if guards reject it.

        Context args override any values set via set_context().
        """
        self.last_secs = None  # stale values must not leak into metrics
        if not text or not text.strip():
            return text
        if not self.is_available():
            return text

        if len(text.split()) < self._pc.min_words:
            log.debug("PostCorrector skip: %d words < min_words", len(text.split()))
            return text

        vocab = vocabulary or self._vocabulary
        rec = recent if recent is not None else self._recent
        ctx = context if context is not None else self._context
        self._effective_ctx = ctx

        if self._abandoned is not None:
            if self._abandoned.is_alive():
                log.warning(
                    "PostCorrector: previous request still hung — skipping this one",
                )
                self._record(text, None, "skipped_busy")
                return text
            self._abandoned = None

        from voiceio.llm_api import _is_local, chat, resolve_api_key
        user_msg = self._build_user_message(text, vocab, rec, ctx)
        resolved = self._prompts.resolve(level)
        system = f"{resolved.system}\n{tone}" if tone else resolved.system
        self._effective_mode = resolved.mode
        # timeout_secs must bound the WALL CLOCK the user waits, but urllib's
        # timeout is per-socket-read — a slowly streaming response can run
        # far past it (observed ~14s with an 8s config). Run the call in a
        # thread and abandon it at the deadline.
        t0 = time.monotonic()
        outcome: dict = {}
        local_key = (
            "local"
            if _is_local(self._cloud.base_url) and not resolve_api_key(self._cloud)
            else None
        )

        def _call() -> None:
            try:
                # A token is seldom less than a character: room for all of it.
                kwargs: dict = {"max_tokens": max(1024, min(len(text), 4096))}
                if local_key is not None:
                    kwargs["api_key"] = local_key
                outcome["response"] = chat(
                    self._client_cfg(), system, user_msg, **kwargs,
                )
            except Exception as e:
                outcome["error"] = e

        worker = threading.Thread(target=_call, daemon=True)
        worker.start()
        worker.join(self._pc.timeout_secs)
        self.last_secs = time.monotonic() - t0
        if worker.is_alive():
            log.debug(
                "PostCorrector deadline (%.1fs) exceeded — keeping original",
                self._pc.timeout_secs,
            )
            self._abandoned = worker
            self._record(text, None, "timeout")
            return text
        if "error" in outcome:
            log.debug("PostCorrector LLM error (%s) — keeping original", type(outcome["error"]).__name__)
            self._record(text, None, "error")
            return text
        response = outcome.get("response")

        if not response:
            log.debug("PostCorrector: empty/failed response — keeping original")
            self._record(text, None, "empty")
            return text

        corrected = _strip_wrapping(response)
        if not corrected:
            log.debug("PostCorrector: response empty after stripping — keeping original")
            self._record(text, None, "empty")
            return text

        if corrected == text:
            self._record(text, corrected, "unchanged")
            return text

        accept, reject_reason = self._guard(text, corrected, mode=resolved.mode, vocabulary=vocab)
        if not accept:
            log.debug("PostCorrector reject (%s) — keeping original", reject_reason)
            self._record(text, corrected, f"rejected_{reject_reason}")
            return text

        log.debug("PostCorrector fixed %d word(s)", len(_changed_words(text, corrected)))
        self._record(text, corrected, "applied")
        return corrected

    def _guard(
        self, text: str, corrected: str, *, mode: str | None = None, vocabulary: str = "",
    ) -> tuple[bool, str]:
        """(accept, reject reason) for the LLM's edit; see guard.py."""
        reason = guard.check(text, corrected, mode or self._prompts.resolve().mode,
                             self._cfg.model.language, [*vocabulary.split(","), *self._spellings])
        return not reason, reason
