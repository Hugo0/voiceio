"""The end of one dictation: decode it, type it, keep it. Made when recording
stops, run in its own thread, and in turn after the dictation before."""
from __future__ import annotations

import logging
import math
import threading
import time
from typing import TYPE_CHECKING

import numpy as np

from voiceio.audio_source import SpeechSpans
from voiceio.privacy import describe_transcript
from voiceio.state import OutputDisposition
from voiceio.typers.manager import TyperManager

if TYPE_CHECKING:
    from voiceio.app import VoiceIO
    from voiceio.core.engine import Transcript
    from voiceio.streaming import StreamingSession

log = logging.getLogger("voiceio")


class _Delivery:
    """The lock held while a text is typed. When it is let go, this keeps what
    the typer says about the text: the next dictation uses the same typer."""

    begun = refused = unfinished = in_clipboard = False

    def __init__(self, lock: threading.Lock, typers: TyperManager) -> None:
        self._lock, self._typers = lock, typers

    def __enter__(self) -> None:
        self._lock.acquire()

    def begin(self) -> None:
        """The text is typed now: what the typer says from here on is about it."""
        if self.begun:
            return
        self.begun = True
        for name in ("refused", "unfinished", "in_clipboard"):
            if getattr(self._typers.typer, name, False) is True:
                setattr(self._typers.typer, name, False)

    def __exit__(self, *exc) -> None:
        if self.begun:
            for name in ("refused", "unfinished", "in_clipboard"):
                setattr(self, name, getattr(self._typers.typer, name, False) is True)
        self._lock.release()


class Finish:
    """A streaming session types its own text as it decodes; without one (batch
    mode) it is typed here."""

    def __init__(self, vio: VoiceIO, audio: np.ndarray | None, gen: int, rid: int, secs: float,
                 speech: SpeechSpans | None = None, session: StreamingSession | None = None,
                 silent: bool = False) -> None:
        self.began = time.monotonic()
        self.vio, self.audio, self.gen, self.rid, self.secs = vio, audio, gen, rid, secs
        self.speech, self.session, self.silent = speech, session, silent
        self.take = vio._take(rid)
        self.delivery = _Delivery(vio._typing, vio._typers)
        self.text = ""
        self.extra: dict = {}     # for the history
        self.classified = False
        self.lost = True          # until all of it is decoded: words missing from the text
        self.claimed = self.delivered = False   # may be typed; was, all of it
        self.part = False         # some of it was typed, or may have been
        self.is_last = True       # no later dictation is on its way
        self.away = ""            # why it was not typed, if the session was locked or left
        # What no model may see, now or as context of a later dictation.
        self.private = getattr(session or self.take.pipeline or vio.engine.pipeline,
                               "raw", False) is True

    def run(self) -> None:
        try:
            with self.vio._hotkey_lock:
                if self.gen in self.vio._get_sm().cancelled:
                    self.lost = False
                    return   # before its audio is saved; consumed in _clean_up
            result = self._decode()
            if result is not None:
                self._settle(result, self._deliver())
        except Exception:
            log.exception("Finishing the dictation failed")
        finally:
            try:
                self._clean_up()
            finally:    # the session refers to this object: both would stay, audio and all
                self.session = self.audio = None

    # ── What was said ───────────────────────────────────────────────────

    def _decode(self) -> Transcript | None:
        """None: no speech in it."""
        vio, session = self.vio, self.session
        title = self.take.title if vio.cfg.data.capture_context else None
        # Snappy clipboard: make the best-so-far text pasteable the moment
        # the user stops, instead of after the (possibly long) final decode.
        if (session is not None and vio.cfg.output.copy_to_clipboard == "live"
                and not vio._typers.pastes_from_clipboard and session.interim_text):
            from voiceio import clipboard_read
            clipboard_read.copy_text(session.interim_text)
        self.extra = vio._retention_extra(self.audio, title)
        if self.speech is not None and self.speech.press is not None:
            self.extra["stop_press_sample"] = self.speech.press
        return self._decode_batch(title) if session is None else self._decode_rest(session, title)

    def _decode_rest(self, session: StreamingSession, title: str | None) -> Transcript:
        """What the session has not decoded yet. It types it, too."""
        from voiceio.core.engine import Transcript
        # This recording's context for its post-processing, set when its
        # final pipeline runs, never one a newer stop set meanwhile.
        session.set_final_context(lambda: self.vio.engine.final_pass(title, self._may_use_model))
        session.set_is_current(self._may_type, self.delivery)
        self.text = session.stop(self.audio, self.speech)
        self.part = session.typed_some
        self.lost = session.final_latency.get("decode_failed") is True
        return Transcript(self.text, session.raw_final_text, session.final_segments,
                          session.final_latency)

    def _decode_batch(self, title: str | None) -> Transcript | None:
        # Trailing silence makes decoders hallucinate (see SpeechSpans).
        audio, speech, take = self.audio, self.speech, self.take
        voiced = audio[:speech.voiced_end(0, len(audio))] if speech else audio
        if not len(voiced):
            self.lost = False
            log.info("No speech heard: nothing typed")
            return None
        with self.vio.engine.final_pass(title, self._may_use_model):
            result = self.vio.engine.transcribe(
                voiced, bias=take.bias, **({"pipeline": take.pipeline} if take.pipeline else {}))
        self.text = "" if result.abort else result.text   # a voice command dropped it
        return result

    def _may_use_model(self) -> bool:
        cancelled = self.vio._get_sm().cancelled
        # Again after the answer, which can take a second.
        allowed = self.gen not in cancelled and self.vio._may_use_model(self.rid) and (
            self.gen not in cancelled and not self.take.password)
        self.private = self.private or not allowed
        return allowed

    # ── Where it goes ───────────────────────────────────────────────────

    def _may_type(self) -> bool:
        """Asked with _typing held, right before the text is typed."""
        vio, sm = self.vio, self.vio._get_sm()
        if sm.may_type(self.gen) and not self.take.password:
            vio._away()
            with vio._hotkey_lock:
                self.away = vio._seat.last    # a press may have had a newer answer
                self.claimed = (not self.away and not self.take.password
                                and sm.claim(self.gen))
                if self.claimed:
                    sm.end_batch(self.gen)   # from here on a cancel is too late
                    self.delivery.begin()
        return self.claimed

    def _deliver(self) -> OutputDisposition:
        """Whose turn it is by now. Batch mode types its text here."""
        vio, gen, session = self.vio, self.gen, self.session
        with self.delivery:
            with vio._hotkey_lock:
                if vio._finalizing is session:
                    vio._finalizing = None
                sm = vio._get_sm()
                disposition = sm.classify_final_output(gen)
                self.classified = True
                if self.claimed and disposition is OutputDisposition.SUPERSEDED:
                    disposition = OutputDisposition.CURRENT     # but typed before that
                if session is not None or not self.text:
                    # A cancel is too late (it would leave a cancelled
                    # entry nobody consumes). Else once it may be typed.
                    sm.end_batch(gen)
                self.is_last = not any(g > gen for g in sm.waiting)
            if session is not None:
                self.delivered = not self.away and not session.delivery_failed
            elif self.text and disposition is OutputDisposition.CURRENT:
                if self._may_type():
                    self.delivered = self._type_batch()
                else:
                    with vio._hotkey_lock:     # cancelled while the session was asked
                        sm.end_batch(gen)
                        disposition = sm.classify_final_output(gen)
        if session is None:
            self.lost = False    # not before: until here, only the recording has the words
        return disposition

    def _type_batch(self) -> bool:
        try:
            self.vio._typers.type_with_fallback(self.text)
            return True
        except Exception as e:
            log.error("Typing the dictation failed (%s); kept in history", type(e).__name__)
            self.vio._copy_untyped(self.text)
            return False

    # ── What is kept of it ──────────────────────────────────────────────

    def _settle(self, result: Transcript, disposition: OutputDisposition) -> None:
        vio, text, session = self.vio, self.text, self.session
        if disposition is OutputDisposition.CANCELLED:
            self._discard()
            log.info("Cancelled dictation discarded")
            return
        if self.take.password:
            if session is not None:
                session.cancel()
            self._discard()
            vio._notify_password()
            return
        if self.lost:
            self.extra["partial"] = True
        if disposition is OutputDisposition.SUPERSEDED:
            self._overtaken(result)
            return
        if text:
            vio._untyped.refuse("")
            if not self._see_to_the_untyped():
                self._discard()
                log.info("Dictation refused by a password field: not kept")
                return
            if self.delivered or session is not None and not self.away:
                if self.is_last:   # else the next text is about to be pasted
                    vio._copy_result_async(text)
                if not self.lost:
                    vio._play_feedback(text)
            self.extra["latency"] = latency = dict(result.latency)
            if session is not None:
                # stop-to-commit: what the user actually waits for
                latency["finalize_total"] = round(time.monotonic() - self.began, 3)
            self._commit(result, result.segments)
            if session is not None:
                self._save_trace(session)
        log.info("Dictation done (%.1fs): %s", self.secs, describe_transcript(text))
        if session is not None and not self.lost:
            vio._mic.tell_nothing_captured(text, self.silent)

    def _keep_untyped(self) -> None:
        # If not all was decoded: until the recovery has all of it.
        self.vio._untyped.keep((math.inf, self.rid), self.text)

    def _see_to_the_untyped(self) -> bool:
        """Keep the text for paste-last unless all of it was typed. False: a
        password field refused it, and nothing of it may be kept on disk."""
        vio = self.vio
        if not self.delivered:
            self.extra["delivery_failed"] = True
            self._keep_untyped()
            if self.away:    # told once the user is back
                vio._untyped.withhold(self.part)
            else:
                vio._notify_delivery_failed(self.part)
        elif vio._not_all_typed(self.delivery):
            if self.delivery.refused:
                vio._untyped.refuse(self.text)      # maybe a password: in memory only
                return False
            self._keep_untyped()
        else:
            if self.delivery.in_clipboard:
                vio._notify_in_clipboard()
            vio._untyped.another_was_typed()
        return True

    def _overtaken(self, result: Transcript) -> None:
        """This one hung, and a later one was typed meanwhile: typed now, the
        words would land in the wrong place."""
        log.info("Dictation overtaken (gen %d, current %d): %s not typed",
                 self.gen, self.vio._generation, describe_transcript(self.text))
        if self.text:
            self.extra["superseded"] = True
            self._keep_untyped()
            self.vio._notify_overtaken(self.part)
            self._commit(result, () if self.session is not None else result.segments)

    def _commit(self, result: Transcript, segments) -> None:
        self.vio.engine.commit(self.text, raw=result.raw, segments=segments, duration=self.secs,
                               extra=self.extra,
                               private=self.private or self.vio._may_be_raw(self.rid))

    def _save_trace(self, session: StreamingSession) -> None:
        from voiceio import retention
        entry = {
            "ts": time.time(), "audio": self.extra.get("audio"), "duration": round(self.secs, 2),
            "latency": self.extra["latency"],
            # Snapshot: a timed-out worker join means the thread may still be
            # appending while we serialize.
            "passes": list(session.trace),
        }
        if "stop_press_sample" in self.extra:
            entry["stop_press_sample"] = self.extra["stop_press_sample"]
        retention.save_trace(self.vio.cfg.data, entry)

    def _discard(self) -> None:
        self.lost = False
        self.vio._discard_cancelled_audio(self.extra)

    # ── Whatever happened ───────────────────────────────────────────────

    def _clean_up(self) -> None:
        """Consume a cancelled entry and its saved audio, release IBus and the
        spool, and leave FINALIZING, so an exception can never strand the daemon
        or leak cancelled data."""
        vio, gen, rid = self.vio, self.gen, self.rid
        with vio._hotkey_lock:
            sm = vio._get_sm()
            if vio._finalizing is self.session:
                vio._finalizing = None
            cancelled = not self.classified and (
                sm.classify_final_output(gen) is OutputDisposition.CANCELLED)
            sm.end_batch(gen)
            if self.session is None:
                vio._show_bubble()   # streaming: with its state, below
        try:
            if cancelled or self.lost and self._at_password():
                vio._discard_cancelled_audio(self.extra)
                vio._untyped.drop((math.inf, rid))
            elif self.lost and self.audio is not None:
                vio._recovery.keep(rid, self.part)
        except Exception:
            log.exception("Keeping the recording failed")
        vio._end_recording(rid)
        vio._finished(gen)

    def _at_password(self) -> bool:
        """A dictation that could not be decoded was for a password field, as far
        as anyone can tell (the one of a locked screen doesn't count): nothing of
        it may be kept."""
        typer = self.vio._typers.typer
        if not (self.take.password or self.delivery.refused
                or typer.name == "ibus" and not self.vio._away() and typer.into_password_field()):
            return False
        self.vio._notify_password()
        return True
