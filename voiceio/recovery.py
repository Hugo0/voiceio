"""Recordings that did not become text at first: decoded again, into history.

Two kinds, both files of the spool: one whose decode failed in this daemon is
tried once more when the decoder works again; one a killed daemon left behind
is decoded at the next start. The spool owns the files, this the second try.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from voiceio import feedback, spool

if TYPE_CHECKING:
    from voiceio.config import Config
    from voiceio.core.engine import Engine
    from voiceio.untyped import Untyped

log = logging.getLogger(__name__)


class Recovery:
    closing = False     # the daemon shuts down: the next one tries again

    def __init__(self, files: spool.Spool, engine: Engine, untyped: Untyped, cfg: Config,
                 sample_rate: int) -> None:
        self.files, self._engine, self._untyped, self._cfg = files, engine, untyped, cfg
        self._rate = sample_rate
        self._lock = threading.Lock()
        self.kept: list[Path] = []      # for retry

    def keep(self, rid: int, typed: bool) -> None:
        """Not all of a dictation could be decoded: keep its recording for
        retry, and say so. `typed`: its last draft was typed."""
        path = self.files.keep(rid, typed)
        if path is None:
            body = "The recording could not be kept. Please say it again."
        elif self.closing:
            body = "The recording is kept. VoiceIO tries again when it next starts."
        else:
            body = "The recording is kept. VoiceIO tries again in a moment."
            with self._lock:
                self.kept.append(path)
        feedback.mic_alert("VoiceIO: not all of your words became text", body, hint="")
        self._trim()

    def _trim(self) -> None:
        old = self.files.over_cap()
        if not old:
            return
        log.warning("spool: deleting %d old recording(s) that could not be decoded", len(old))
        feedback.notify("VoiceIO: too many recordings are waiting",
                        "They could not be turned into text so far. "
                        f"The oldest ({len(old)}) will be deleted.", urgent=True)
        for path in old:
            with self._lock:
                if path in self.kept:
                    self.kept.remove(path)
            path.unlink(missing_ok=True)

    def retry(self) -> None:
        """While idle and the decoder works: decode what `keep` kept, once.
        What fails again waits for the next start."""
        with self._lock:
            kept, self.kept = self.kept, []

        def run() -> None:
            self.decode([(path, np.fromfile(path, dtype=np.float32)) for path in kept], retry=True)
        if kept:
            threading.Thread(target=run, daemon=True, name="spool-retry").start()

    def orphans(self) -> None:
        """Decode recordings a killed daemon left in the spool."""
        self._trim()
        found = []
        for path, audio, rate in spool.orphans():
            if rate != self._rate:
                log.warning("spool: %s is at %d Hz, not %d; left as is", path.name, rate, self._rate)
                continue
            found.append((path, audio))
        self.decode(found)

    def decode(self, recordings: list[tuple[Path, np.ndarray]], *, retry: bool = False) -> None:
        """Decode spooled recordings into history and delete them. No model gets
        one: what app or field it was for is not known any more. ``retry``: the
        first decode failed in this daemon, and the user was told so."""
        from voiceio import history
        rate = self._rate
        texts, done, typed = [], [], False
        secs = failed = empty = 0.0
        for path, audio in recordings:
            took = len(audio) / rate
            try:
                with self._engine.final_pass(None, lambda: False):
                    result = self._engine.transcribe(audio, bias=self._engine.bias())
            except Exception:
                log.exception("spool: could not decode %s (%.0fs); left for the next start",
                              path.name, took)
                failed += took
                continue
            done.append(path)
            if text := (result.text or "").strip():
                history.append(text, raw=result.raw, duration=took,
                               extra={"recovered": True}, cfg=self._cfg.history)
                texts.append(text)
                spoken = spool.spoken(path)
                self._untyped.keep(spoken, text)
                typed = typed or spool.was_typed(path) or spoken in self._untyped.pasted
                secs += took
            else:
                empty += took
        if texts:
            what = "a dictation" if len(texts) == 1 else f"{len(texts)} dictations"
            why = "failed at first" if retry else "cut off when voiceio stopped"
            feedback.notify(f"VoiceIO recovered {what}",
                            f"{secs:.0f}s {why}, {feedback.words(' '.join(texts))}. "
                            + ("" if not typed
                               else "The first part was typed already. " if retry and len(texts) == 1
                               else "Part of it may have been typed already. ")
                            + "`voiceio paste-last` types all of it.", urgent=True)
            log.info("spool: recovered %.0fs into history", secs)
        if retry and failed and not self.closing:
            feedback.notify("VoiceIO: the second try failed too",
                            f"The recording ({failed:.0f}s) is kept. "
                            "VoiceIO tries again when it next starts.", urgent=True)
        if retry and empty:
            feedback.notify("VoiceIO: the second try found no words",
                            f"The recording ({empty:.0f}s) holds no speech.")
        for path in done:   # not before the user knows
            path.unlink(missing_ok=True)
