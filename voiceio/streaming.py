"""Streaming transcription: when to decode what, while the user speaks.

Interim passes decode the un-frozen tail about once a second; long tails are
frozen at speech pauses so stop only decodes the rest; the final pass runs
when the user stops. What reaches the screen, and how, is display.TypedText.
"""
from __future__ import annotations

import contextlib
import logging
import re
import subprocess
import threading
import time
import unicodedata
from typing import TYPE_CHECKING, Callable

import numpy as np

from voiceio.audio_source import SpeechSpans, speech_of
from voiceio.core.decoders.base import Bias, DecodeResult, transcribe_timeout
from voiceio.core.decoders.catalog import runtime_of
from voiceio.privacy import describe_transcript
from voiceio.display import TypedText
from voiceio.typers.base import StreamingTyper, describe_error

if TYPE_CHECKING:
    from voiceio.audio_source import AudioSource
    from voiceio.core.decoders.base import Decoder
    from voiceio.core.pipeline import Pipeline
    from voiceio.typers.base import TyperBackend

log = logging.getLogger(__name__)

# Incremental finalization: a freeze cut is only safe at a speech pause.
_FREEZE_SILENCE_WINDOW_SECS = 0.3
# Quiet is judged RELATIVE to the tail's own level: mic gains vary wildly
# and the decode path normalizes audio anyway, so an absolute threshold
# would read a quiet mic's speech as silence (mid-word cuts) and a hot
# noise floor as speech (freeze never fires).
# Calibrated on real recordings: between-words noise floor sits at
# ~0.27-0.38 of overall tail RMS, speech windows at >=0.9. 0.6 separates
# both with margin; 0.15 never fired on a mic with a normal noise floor.
_FREEZE_SILENCE_RATIO = 0.6
_FREEZE_SILENCE_FLOOR = 1e-4  # digital silence is always quiet
# How far past freeze_secs to look for a pause. Real speech has a usable
# pause every ~5s (measured: longest pause-free stretch 5.6s in a 3min
# "continuous" note), so 8s of search span almost always finds one. When it
# doesn't, the tail is cut at its quietest window anyway: a cut at a soft
# spot beats re-decoding an ever-growing tail at stop (observed: 17 long
# dictations never froze, one decoding 121s of audio after stop).
_FREEZE_SEARCH_SECS = 8.0
# Pause freezes: when the recorder reports a speech pause (its VAD heard
# silence_duration of non-speech), the tail up to that pause is frozen as soon
# as it holds this much audio, rather than waiting for freeze_secs. Stop then
# decodes only the speech after the last pause instead of up to
# freeze_secs + search span of it.
_PAUSE_FREEZE_MIN_SECS = 4.0
# The pause is reported once the silence has lasted a while: cut this far
# before that point so the cut sits inside the silence, not at its edge.
_PAUSE_CUT_BACKOFF_SECS = 0.3
# Whisper conditions on ~224 prompt tokens; more frozen context is wasted.
_FREEZE_CONTEXT_CHARS = 400
# A decoder with no text prompt (Parakeet) decodes each frozen piece as a
# whole utterance and ends it with a period: "I'm writing as. I speak." The
# audio this far on either side of a cut, decoded in one piece, shows whether
# a sentence really ends there.
_CUT_WINDOW_SECS = 3.0


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))


def _find_freeze_cut(
    tail: np.ndarray, sample_rate: int, min_secs: float, *, force: bool = False,
) -> int | None:
    """Sample index of the best freeze cut in `tail`, or None.

    Searches tail[min_secs : min_secs+_FREEZE_SEARCH_SECS] for the quietest
    300ms window below the relative silence threshold and cuts at that
    window's end. Searching the interior (rather than requiring the pass to
    land on a trailing pause) is what makes freezing actually fire on real
    speech: a pass's trailing 300ms is almost never a pause, but the
    interior of a 15-35s span almost always contains one.
    """
    win = int(_FREEZE_SILENCE_WINDOW_SECS * sample_rate)
    start = int(min_secs * sample_rate)
    end = min(len(tail), int((min_secs + _FREEZE_SEARCH_SECS) * sample_rate))
    if end - start < win:
        return None
    threshold = max(_FREEZE_SILENCE_RATIO * _rms(tail[:end]), _FREEZE_SILENCE_FLOOR)
    best_cut, best_rms = None, float("inf") if force else threshold
    for i in range(start, end - win + 1, win // 2):
        window_rms = _rms(tail[i:i + win])
        if window_rms < best_rms:
            best_rms = window_rms
            best_cut = i + win
    return best_cut


def _join_text(a: str, b: str) -> str:
    """Join two transcript fragments with a single space."""
    a, b = a.strip(), (b or "").strip()
    if not a:
        return b
    if not b:
        return a
    return a + " " + b


_SENTENCE_END = (".", "?", "!")


def _bare(word: str) -> str:
    return re.sub(r"[^\w']", "", word).lower()


def _join_at_cut(left: str, right: str, across: str) -> str:
    """Join two pieces decoded on either side of a cut, punctuated the way
    `across` (the audio around the cut, decoded in one piece) punctuates
    the two words that meet there: a period the cut put after the left word
    is dropped, or becomes the comma `across` has, and the right word takes
    its case. A real sentence end, or words `across` does not have, leave
    the join as decoded."""
    left, right = left.strip(), (right or "").strip()
    if not left.endswith(_SENTENCE_END) or not right:
        return _join_text(left, right)
    last, first = left.split()[-1], right.split()[0]
    words = across.split()
    for a, b in zip(words, words[1:]):
        if _bare(a) == _bare(last) and _bare(b) == _bare(first):
            if not a.endswith(_SENTENCE_END):
                left = left[:-1] + re.search(r"\W*$", a).group()
                if b[0].islower():
                    right = right[0].lower() + right[1:]
            break
    return _join_text(left, right)


# "Nothing was said since": the audio stays below this share of the speaking
# level (the loud 100 ms windows of the last seconds), the ratio PauseDetector
# uses too. It may be louder for as long as the key press that stops a
# recording is, its release included; a short word ("no") lasts longer.
_QUIET_WINDOW_SECS = 0.1
_QUIET_RATIO = 0.2
_QUIET_LEVEL_SECS = 10.0
_CLICK_WINDOW_SECS = 0.01
_QUIET_CLICK_SECS = 0.08


def _window_rms(samples: np.ndarray, win: int) -> np.ndarray:
    """RMS of consecutive windows, the shorter last one included."""
    whole = len(samples) // win * win
    out = np.sqrt(np.mean(np.square(samples[:whole].reshape(-1, win), dtype=np.float64), axis=1))
    return np.append(out, _rms(samples[whole:])) if whole < len(samples) else out


class _Settled:
    """The tail from `start`, decoded at a speech pause the way the final pass
    would. While nothing more is said, that is the final result."""

    def __init__(self, start: int, end: int, bias: Bias) -> None:
        self.start, self.end, self.bias = start, end, bias
        self.result: DecodeResult | None = None
        self.done = threading.Event()


class _Across:
    """The audio around a freeze cut, decoded in one piece (see _join)."""

    def __init__(self) -> None:
        self.text: str | None = None    # None: the decode failed
        self.done = threading.Event()


def _letters(text: str) -> str:
    """To compare two texts: no case, punctuation or spaces (which Chinese,
    Japanese and Thai don't have)."""
    return "".join(c for c in text.casefold() if unicodedata.category(c)[0] in "LMN")


# stop() called without a snapshot: read the recorder once, at the stop.
_OMITTED = object()


class StreamingSession:
    """Manages one streaming transcription cycle.

    What each pass decoded is shown by display.TypedText: replaced as a whole
    in a preedit, typed as far as two passes agree by a keystroke typer.

    On stop: one final char-level diff correction to fix accumulated drift.

    The session holds a reference to the recorder only during active
    recording. On stop(), the caller passes an audio snapshot and the
    session releases the recorder reference.

    `recorder` is any `voiceio.audio_source.AudioSource` — the desktop's
    microphone `AudioRecorder`, or a `PushAudioSource` fed from a socket. The
    session pulls (`get_audio_so_far()`) rather than being pushed to, so a
    producer that stalls delays interim text without stalling the session.
    The parameter keeps its historical name for callers passing positionally.
    """

    def __init__(
        self,
        decoder: Decoder,
        typer: TyperBackend,
        recorder: AudioSource,
        generation: int = 0,
        pipeline: Pipeline | None = None,
        on_typer_broken: Callable[[], None] | None = None,
        is_current: Callable[[], bool] | None = None,
        on_interim: Callable[[str], None] | None = None,
        freeze_secs: float = 15.0,
        bias: Bias | None = None,
        on_settled: Callable[[str | None, str, int], None] | None = None,
        pause_backoff_secs: float = _PAUSE_CUT_BACKOFF_SECS,
        type_live: bool = True,
    ):
        self._decoder = decoder
        # Captured once per session: vocabulary/prompt changes made while this
        # recording runs apply to the next one, never halfway through this.
        # The one exception is set_bias(): on-screen terms read just after
        # the start.
        self._bias = bias or Bias()
        self._type_live = type_live
        self._hold = not type_live or getattr(pipeline, "rewrites", False)
        self._display = TypedText(typer, hold=self._hold)
        # Output-ownership gate: the app sets this so a superseded session (its
        # generation was overtaken by a newer recording) stops emitting ANY
        # typer output on the final path, which would otherwise corrupt the new
        # session's text on non-IBus typers. Defaults to "always current".
        self._is_current = is_current or (lambda: True)
        # Held while the final text is typed. Taken before the apply lock.
        self._typing: contextlib.AbstractContextManager = contextlib.nullcontext()
        self._cancelled = self._taken_back = False
        self._final_shown = False
        # Held to set one of the two: never both, and never for long.
        self._outcome = threading.Lock()
        self._recorder: AudioSource | None = recorder
        self._sample_rate = recorder.sample_rate
        self._generation = generation
        if pipeline is None:
            from voiceio.core.pipeline import Pipeline
            pipeline = Pipeline([])
        self._pipeline = pipeline
        self._on_typer_broken = on_typer_broken
        self._on_interim = on_interim
        # Called once per speech pause the recorder reports, from the worker
        # thread: the decoder's text of everything said up to it (None if that
        # decode failed), the same after the pipeline, and the pause's sample
        # offset. With it, every pause is decoded, however short the speech
        # before it. The server's hands-free conversation needs it to tell
        # whether a turn has ended.
        self._on_settled = on_settled
        self._pause_taken: int | None = None    # the pause this pass answers
        self._pause_backoff_secs = pause_backoff_secs
        self._pending = threading.Event()
        self._stop_event = threading.Event()
        # The final pass runs in stop()'s thread, concurrently with whatever
        # interim the worker has in flight. A freeze in flight is progress the
        # final pass builds on, so it waits for that (freeze lock); an interim
        # is not, so it is abandoned — never waited for. Display updates are
        # serialized (apply lock) so an abandoned interim can't type over the
        # final text.
        self._freeze_lock = threading.Lock()
        # Sample offset where an in-flight freeze will end, else None: lets
        # stop() decode the rest in parallel instead of waiting for it.
        self._freeze_pending_end: int | None = None
        self._apply_lock = threading.Lock()
        # The text pipeline runs outside the apply lock (it can be slow: LLM
        # post-correction), so cancel() never waits behind it.
        self._pipeline_lock = threading.Lock()
        # Set once the previous dictation types nothing more: until then this
        # one shows nothing, so the two never edit each other's text.
        self._after: tuple[threading.Event, ...] = ()
        # The final text as decoded and processed, whether or not it reached
        # the screen (a failed injection must not lose it: history keeps it).
        self._result: str | None = None
        # Per-recording post-processing context for the final pass (see
        # Engine.final_pass); None: whatever the pipeline holds.
        self._final_context: Callable[[], contextlib.AbstractContextManager] | None = None
        self.delivery_failed = False
        self._worker_thread: threading.Thread | None = None
        self._final_audio: np.ndarray | None = None  # set on stop
        # The recorder's speech spans as of the stop, for the final pass
        # (the recorder itself may be recording the next dictation by then).
        self._final_speech: SpeechSpans | None = None
        # Incremental finalization: audio before _frozen_samples has already
        # been beam-decoded into _frozen_raw and is never decoded again.
        # Interim and final passes only decode the tail after this offset.
        self._freeze_secs = freeze_secs
        # Sample offset of the latest speech pause the recorder reported.
        self._pause_at: int | None = None
        # The latest tail decode good enough to be the final one (_settle).
        self._settled: _Settled | None = None
        # The decode of the audio around each freeze cut, by its sample (_join).
        self._across: dict[int, _Across] = {}
        self._frozen_samples = 0
        self._frozen_raw = ""
        self._frozen_segments: list[dict] = []
        # Decode backpressure: when the CPU is contended, decodes slow down
        # and 1s-tick interim passes would queue back-to-back, each covering
        # a longer tail — a starvation spiral. Require at least as much NEW
        # audio as the last decode took before starting another interim.
        self._last_decode_end = 0     # samples covered by the last decode
        self._any_words = False       # an interim found some
        self._wordless_end = 0        # samples covered by the last interim, if none did
        self._shown_samples = 0       # samples covered by the newest interim text
        self._last_decode_secs = 0.0  # how long that decode took
        # Raw (pre-pipeline) text + confidence of the final pass, for history
        self.raw_final_text: str | None = None
        self.final_latency: dict = {}
        self.final_segments: list[dict] = []
        # Per-pass decode trace (interim/freeze/final) for debugging,
        # profiling, and future training. Persisted via retention.save_trace.
        self.trace: list[dict] = []
        self._t0 = time.monotonic()

    @property
    def raw(self) -> bool:
        """The words as recognised (the polish level "raw")."""
        return self._pipeline.raw

    @property
    def typed_some(self) -> bool:
        """At the end: some of the text reached the app, or may have."""
        if isinstance(self._display.typer, StreamingTyper):     # all of it or nothing
            return bool(self._display.text) and self._final_shown and not self.delivery_failed
        return bool(self._display.text) or self._display.uncertain

    @property
    def interim_text(self) -> str:
        """Best-so-far text (post-pipeline). Safe to read while finalizing."""
        return self._display.latest or self._display.text

    @property
    def wordless_secs(self) -> float:
        """How much of the recording was decoded without finding one word; 0
        once a word was found (failed decodes don't count)."""
        return self._wordless_end / self._sample_rate

    def set_is_current(self, is_current: Callable[[], bool],
                       typing: contextlib.AbstractContextManager | None = None) -> None:
        """Install the output-ownership gate (see __init__), asked right before
        the final text is typed, with `typing` held: the lock that keeps two
        dictations from typing at the same time.
        """
        self._is_current = is_current
        self._typing = typing or self._typing

    def set_after(self, *prior_done: threading.Event) -> None:
        """Show nothing until the dictation stopped before this one has typed
        its final text, and a cancelled one has taken back its own: its char-level correction deletes back from the end of
        what IT typed, so it must never run after this session typed past that.
        (The final pass starts only after that: outputs.py.)"""
        self._after = prior_done

    def set_final_context(self, factory) -> None:
        """`factory()` gives the context manager the final pipeline runs
        in: this recording's title and vocabulary, set atomically."""
        self._final_context = factory

    def set_typer(self, typer: TyperBackend) -> None:
        """Swap the output backend mid-session (used when the user switches
        the input source away from voiceio and we fall back to clipboard).

        Resets the typed-text tracking: the old backend's on-screen state
        (e.g. a stranded IBus preedit) no longer belongs to us.
        """
        with self._apply_lock:
            if self._cancelled or self._final_shown:
                return
            self._new_display(typer)

    def _new_display(self, typer: TyperBackend) -> None:
        """Start typing afresh. What was only shown or held back so far is on
        no screen: it is still to be typed if the final decode fails."""
        old = self._display
        self._display = TypedText(typer, hold=self._hold)
        if isinstance(old.typer, StreamingTyper) or not old.text:
            self._display.latest = old.latest
        self._display.uncertain = old.uncertain

    def _detach_recorder(self) -> None:
        """Release the recorder reference without clobbering a newer session's
        speech-pause callback."""
        recorder, self._recorder = self._recorder, None
        if recorder is None:
            return
        clear = getattr(recorder, "clear_on_speech_pause", None)
        if callable(clear):
            clear(self._on_vad_pause)
        elif getattr(recorder, "_on_speech_pause", None) == self._on_vad_pause:
            recorder.set_on_speech_pause(None)

    def detach(self) -> None:
        """The recording stopped: end interim passes and let go of the
        recorder now, synchronously — it may be recording the next
        dictation before the final pass (stop()) even starts."""
        self._stop_event.set()
        self._pending.set()
        self._detach_recorder()

    def start(self) -> None:
        """Begin streaming. Recorder must already be started by caller."""
        self._recorder.set_on_speech_pause(self._on_vad_pause)
        self._worker_thread = threading.Thread(
            target=self._worker_loop, daemon=True,
        )
        self._worker_thread.start()
        log.debug("Streaming session started (gen=%d)", self._generation)

    def stop(self, audio=_OMITTED,
             speech: SpeechSpans | None = None) -> str:
        """Stop streaming, run final transcription, return full text.

        Args:
            audio: Final audio snapshot from recorder.stop(). The session
                   uses this for the final transcription and never reads
                   the recorder (which may be recording the next dictation
                   by now). None means the recording kept nothing: no final
                   pass. Omitted, the recorder is read once, here.
            speech: Where the recorder's VAD heard speech in `audio` and
                   where the stop press began the tail
                   (recorder.speech_spans() at the stop). The final pass
                   decodes the tail after the press only up to its speech.
        """
        if audio is _OMITTED:
            recorder = self._recorder
            audio = recorder.get_audio_so_far() if recorder is not None else None
        self._final_audio = audio
        self._final_speech = speech
        self.detach()   # wake the worker so it exits; never read the recorder again
        try:
            if self._cancelled:
                return self._display.text
            dur = len(audio) / self._sample_rate if audio is not None else 0.0
            pre = self._decode_past_pending_freeze(audio)
            # Wait for an in-flight freeze (bounded like a decode), never for an
            # in-flight interim: its result is discarded anyway.
            if self._freeze_lock.acquire(timeout=transcribe_timeout(dur) + 2):
                try:
                    if not self._cancelled:
                        # Every snapshot the recorder kept is decoded (it
                        # already dropped sub-0.3s takes).
                        self._transcribe_and_apply(min_seconds=0.0, final=True, pre=pre)
                except Exception as e:
                    # Not the transcript: a typer error can carry its argv.
                    log.error("Final transcribe/apply error (%s)", type(e).__name__)
                    log.debug("Final transcribe/apply error", exc_info=True)
                    if self._result is None:
                        self.final_latency["decode_failed"] = True
                finally:
                    self._freeze_lock.release()
            else:
                log.warning("Freeze pass did not finish in time (gen=%d)", self._generation)
                self.final_latency["decode_failed"] = True
                self._commit_interim_on_final()
        finally:
            if self._cancelled:
                self.cancel()     # its preview is gone before the next dictation types
            self._final_audio = None  # release memory
            self._final_speech = None
            self._detach_recorder()
        log.debug("Streaming session stopped, typed: %s", describe_transcript(self._display.text))
        if self._result is not None and not self._cancelled:
            return self._result
        return self._display.text

    def set_bias(self, bias: Bias) -> None:
        """Bias for passes that START from now on (one in flight keeps the
        one it began with): the on-screen terms, captured off the hotkey path
        after the session started."""
        self._bias = bias

    def set_pipeline(self, pipeline: Pipeline) -> None:
        """Process the text with `pipeline` from now on: which app it goes to
        was only known after the session started."""
        with self._pipeline_lock, self._apply_lock:
            self._pipeline = pipeline
            self._hold = not self._type_live or pipeline.rewrites
            if not self._display.text:
                self._new_display(self._display.typer)

    def cancel(self) -> bool:
        """Abandon the dictation: stop decoding and take back what was shown
        (IBus preedit cleared, typed interim words deleted). False when the
        final text is already out — too late to cancel. Waits for what is being
        typed at the moment; mark_cancelled() doesn't."""
        self.detach()
        if not self.mark_cancelled():
            return False
        with self._apply_lock:
            if self._taken_back:
                return True
            self._taken_back = True
            try:
                self._display.clear()
            except Exception as e:  # noqa: BLE001 — cancelled all the same
                log.warning("Cancel: could not take back the typed text (%s)",
                            type(e).__name__)
        log.debug("Streaming session cancelled (gen=%d)", self._generation)
        return True

    def mark_cancelled(self) -> bool:
        """The final text will not be typed. False: too late."""
        with self._outcome:
            self._cancelled = not self._final_shown
            return self._cancelled

    def _claim_final(self) -> bool:
        """Whether the final text may be typed. If so, a cancel is too late."""
        if self._cancelled or not self._is_current():
            return False
        with self._outcome:
            self._final_shown = not self._cancelled
            return self._final_shown

    def _decode_past_pending_freeze(self, audio: np.ndarray | None):
        """If a freeze is decoding on the final lane, decode the audio after
        its cut on the draft lane meanwhile, so stop waits for the longer of
        the two instead of their sum. Returns (start_sample, result) or None."""
        end = self._freeze_pending_end
        draft = getattr(self._decoder, "draft", None)
        if end is None or draft is None or audio is None or len(audio) <= end:
            return None
        voiced = self._voiced(audio, end, len(audio), final=True)
        if not len(voiced) or self._quiet_after(audio, end, len(audio), final=True):
            return None   # nothing to decode: the final pass decodes nothing either
        if self._drafts_are_final:
            self._start_across(audio, end)
        try:
            return end, draft.decode(voiced, final=True, bias=self._tail_bias())
        except Exception:  # noqa: BLE001 — the normal final path still runs
            log.debug("Parallel tail decode failed; decoding after the freeze", exc_info=True)
            return None

    def _on_vad_pause(self) -> None:
        """Called from audio thread on speech pause. Signals worker, and
        remembers where the pause is: a clean place to freeze."""
        recorder = self._recorder
        audio = recorder.get_audio_so_far() if recorder is not None else None
        if audio is not None:
            self._pause_at = len(audio)
        self._pending.set()

    def _worker_loop(self) -> None:
        """Worker thread: wake on Event, transcribe, apply diff."""
        while not self._stop_event.is_set():
            if self._on_settled is None:
                self._pending.clear()
            self._pending.wait(timeout=1.0)
            if self._on_settled is not None:
                # After the wait: a pause reported during the last decode must
                # not wait for the next tick.
                self._pending.clear()
            if self._stop_event.is_set():
                break
            try:
                self._transcribe_and_apply()
                if self._on_settled is None:    # there, the next pause must not wait
                    self._prepare_join()
            except (subprocess.SubprocessError, OSError) as e:
                # This session types nothing more (TypedText.uncertain): another
                # typer for the next one.
                log.warning("Typer '%s' failed in streaming (%s), requesting re-probe",
                            self._display.typer.name, describe_error(e))
                if self._on_typer_broken:
                    self._on_typer_broken()
            except Exception:
                log.exception("Streaming transcribe/apply error (non-fatal)")
            if self._on_settled is not None:
                self._report_settled()

    def _report_settled(self) -> None:
        """Tell on_settled what the pass that has just run made of its pause."""
        pause, self._pause_taken = self._pause_taken, None
        recorder = self._recorder
        audio = recorder.get_audio_so_far() if recorder is not None else None
        if pause is None or audio is None:
            return
        s, raw = self._settled, None
        if self._frozen_samples >= pause - int(self._pause_backoff_secs * self._sample_rate):
            raw = self._frozen_raw
        elif (s is not None and s.result is not None and s.start == self._frozen_samples
                and (s.end >= pause or self._still_stands(s, audio, pause, final=False))):
            raw = _join_text(self._frozen_raw, s.result.text)
        text = ""
        if raw:
            with self._pipeline_lock:
                text = self._pipeline(raw).text
        self._on_settled(raw, text, pause)

    def _voiced(self, audio: np.ndarray, start: int, end: int, final: bool) -> np.ndarray:
        """audio[start:end], less the silent part of a stop tail (see
        SpeechSpans): given only silence, a decoder writes its context prompt
        back or a stock phrase ("Thank you for watching."). Audio before the
        stop press is never cut; empty when the span is silent tail only,
        which then decodes to nothing."""
        speech = self._final_speech if final else speech_of(self._recorder)
        if speech is not None:
            end = speech.voiced_end(start, end)
        return audio[start:end]

    def _quiet_after(self, audio: np.ndarray, at: int, end: int, final: bool) -> bool:
        """Nothing was said in audio[at:end]: the recorder's VAD and the level
        both say so. Either alone can miss a quiet speaker, whose words must
        never be skipped: without a VAD (the server) this is never known."""
        if end <= at:
            return True
        speech = self._final_speech if final else speech_of(self._recorder)
        if speech is None or not speech.silent_after(at, end):
            return False
        win = int(_QUIET_WINDOW_SECS * self._sample_rate)
        before = audio[max(0, at - int(_QUIET_LEVEL_SECS * self._sample_rate)):at]
        if len(before) < win:
            return False
        quiet = _QUIET_RATIO * float(np.percentile(_window_rms(before, win), 90))
        if quiet < _FREEZE_SILENCE_FLOOR:
            return False    # no speech before `at` to compare with
        loud = _window_rms(audio[at:end], int(_CLICK_WINDOW_SECS * self._sample_rate)) > quiet
        return int(np.count_nonzero(loud)) * _CLICK_WINDOW_SECS <= _QUIET_CLICK_SECS

    def _still_stands(self, s: _Settled, audio: np.ndarray, end: int, final: bool) -> bool:
        """The settled decode says all that a decode up to `end` would: nothing
        was said since, and it heard the last word to its end. A Parakeet
        interim can end right after the word, whose last sound it clips."""
        if s.end >= end:
            return s.end == end
        speech = self._final_speech if final else speech_of(self._recorder)
        return (self._quiet_after(audio, s.end, end, final)
                and speech is not None and speech.padded(s.end, end))

    @property
    def _drafts_are_final(self) -> bool:
        """A sherpa decoder has one quality: every interim could be the final."""
        name = getattr(self._decoder, "name", "")
        return isinstance(name, str) and runtime_of(name) == "sherpa-onnx"

    def _settle(self, audio: np.ndarray, voiced: np.ndarray) -> DecodeResult | None:
        """Decode the tail as the final pass would and keep the result for it:
        at a pause the user has often finished, and pressing stop then needs
        no decode at all. None when stop came first, or when Whisper's first
        pass looks failed: its retries are for text that is certainly final."""
        settled = _Settled(self._frozen_samples, len(audio), self._tail_bias())
        with self._freeze_lock:     # stop() either sees this decode or prevents it
            if self._stop_event.is_set():
                return None
            self._settled = settled
        try:
            once = getattr(self._decoder, "decode_once", None)
            settled.result = (once(voiced, bias=settled.bias) if once
                              else self._decoder.decode(voiced, final=True, bias=settled.bias))
            return settled.result
        finally:
            settled.done.set()

    def _settled_result(self, audio: np.ndarray, end: int, final: bool) -> DecodeResult | None:
        """The settled decode, waited for if it is running, when it stands for
        the tail up to `end`: same start, same bias, nothing said since."""
        s = self._settled
        if (s is None or s.start != self._frozen_samples or s.bias != self._tail_bias()
                or not self._still_stands(s, audio, end, final)):
            return None
        s.done.wait(transcribe_timeout((s.end - s.start) / self._sample_rate))
        return s.result

    def _decode_final(self, audio: np.ndarray, voiced: np.ndarray) -> DecodeResult:
        """The tail at final quality: the settled decode if it still stands,
        else a new one, on the lane that is free."""
        result = self._settled_result(audio, len(audio), final=True)
        if result is not None:
            return result
        decoder = self._decoder
        if self._settled is not None and not self._settled.done.is_set():
            # Speech went on after the pause: don't queue behind its decode.
            decoder = getattr(decoder, "draft", None) or decoder
        return decoder.decode(voiced, final=True, bias=self._tail_bias())

    def _tail_bias(self) -> Bias:
        """Session bias plus the frozen-text suffix, which conditions the tail
        decode so sentences stay coherent across a freeze cut."""
        context = self._frozen_raw[-_FREEZE_CONTEXT_CHARS:] if self._frozen_raw else None
        return self._bias.with_context(context)

    def _join(self, audio: np.ndarray, cut: int, left: str, right: str, final: bool) -> str:
        """`left` + `right`, decoded on either side of sample `cut`. A sherpa
        decoder (Parakeet), which takes no prompt, decodes the audio around
        the cut once more, so the join is punctuated like one utterance (see
        _join_at_cut). Whisper continues from the frozen text it is prompted
        with, distil-* models included."""
        if not left.endswith(_SENTENCE_END) or not right or not self._drafts_are_final:
            return _join_text(left, right)
        around = self._across.get(cut)
        if around is None:
            around = self._across[cut] = _Across()
            self._decode_across(around, self._window(audio, cut, final))
        deadline = time.monotonic() + transcribe_timeout(2 * _CUT_WINDOW_SECS)
        while not around.done.wait(0.1) and not self._cancelled and time.monotonic() < deadline:
            pass
        if around.text is None:
            return _join_text(left, right)
        return _join_at_cut(left, right, around.text)

    def _window(self, audio: np.ndarray, cut: int, final: bool) -> np.ndarray:
        """The audio around a cut, copied: a slow decode must not keep the
        whole recording."""
        width = int(_CUT_WINDOW_SECS * self._sample_rate)
        return self._voiced(audio, max(0, cut - width), cut + width, final).copy()

    def _decode_across(self, around: _Across, window: np.ndarray) -> None:
        try:
            around.text = self._decoder.decode(window, final=True, bias=self._bias).text
        except Exception:  # noqa: BLE001 — the pieces still join as decoded
            log.debug("Decode across a freeze cut failed", exc_info=True)
        finally:
            around.done.set()

    def _prepare_join(self) -> None:
        """Decode the audio around the last cut as soon as all of it is
        recorded, so that neither the next freeze nor stop has to."""
        cut = self._frozen_samples
        if (not cut or not self._drafts_are_final or not self._frozen_raw.endswith(_SENTENCE_END)
                or cut in self._across):
            return
        recorder = self._recorder
        audio = recorder.get_audio_so_far() if recorder is not None else None
        if audio is None or len(audio) < cut + int(_CUT_WINDOW_SECS * self._sample_rate):
            return
        with self._freeze_lock:     # stop() either sees this decode or prevents it
            if self._stop_event.is_set():
                return
            around = self._across[cut] = _Across()
        self._decode_across(around, self._window(audio, cut, final=False))

    def _start_across(self, audio: np.ndarray, cut: int) -> None:
        """At stop, less than a window after the last cut: decode around it
        beside the tail, not after it."""
        if cut in self._across:
            return
        around = self._across[cut] = _Across()
        try:
            threading.Thread(target=self._decode_across, args=(around, self._window(audio, cut, True)),
                             daemon=True, name="decode-across").start()
        except RuntimeError:    # no more threads: the pieces join as decoded
            log.debug("Decode across a freeze cut could not start", exc_info=True)
            around.done.set()

    def _said_nothing_new(self, audio: np.ndarray) -> bool:
        """Silence since the last settled or frozen audio: another interim
        would decode the same words again, every second of a long pause."""
        s = self._settled
        if s is not None and s.start == self._frozen_samples and s.result is not None:
            return self._still_stands(s, audio, len(audio), final=False)
        at = self._frozen_samples
        return at > 0 and self._quiet_after(audio, at, len(audio), final=False)

    def _pause_cut(self, tail_len: int) -> int | None:
        """Tail offset to freeze at: the latest reported speech pause, once
        the speech before it is long enough to decode on its own."""
        pause, self._pause_at = self._pause_at, None
        self._pause_taken = pause
        if self._freeze_secs <= 0 or pause is None:
            return None
        # Cut inside the pause, not at its end: speech may resume right there.
        cut = pause - self._frozen_samples - int(self._pause_backoff_secs * self._sample_rate)
        if cut < _PAUSE_FREEZE_MIN_SECS * self._sample_rate or cut > tail_len:
            return None
        return cut

    def _long_tail_cut(self, tail: np.ndarray) -> int | None:
        """Tail offset to freeze at once the tail outgrows freeze_secs: its
        quietest interior window (see _find_freeze_cut)."""
        if self._freeze_secs <= 0 or len(tail) < self._freeze_secs * self._sample_rate:
            return None
        # Past the whole search span with no pause found: force a cut.
        force = len(tail) >= (self._freeze_secs + _FREEZE_SEARCH_SECS) * self._sample_rate
        return _find_freeze_cut(tail, self._sample_rate, self._freeze_secs, force=force)

    def _freeze_chunk(self, audio: np.ndarray, chunk: np.ndarray, cut: str = "long") -> None:
        """Beam-decode `chunk` (the tail up to a pause cut) and freeze it.

        On decode failure the boundary is left untouched — the audio will be
        decoded again by a later pass (never treat lost audio as silence).
        """
        t0 = time.monotonic()
        start = self._frozen_samples
        voiced = self._voiced(audio, start, start + len(chunk), final=False)
        chunk_text, segments = "", ()
        if len(voiced):
            try:
                result = (self._settled_result(audio, start + len(chunk), final=False)
                          or self._decoder.decode(voiced, final=True, bias=self._tail_bias()))
            except Exception:
                log.exception("Freeze decode failed (boundary unchanged)")
                return
            chunk_text, segments = result.text, result.segments
        self._frozen_raw = self._join(audio, start, self._frozen_raw, chunk_text, final=False)
        t_decode = time.monotonic() - t0
        self._frozen_samples += len(chunk)
        self._frozen_segments.extend(segments)
        self._last_decode_end = len(audio)
        self._last_decode_secs = t_decode
        self.trace.append({
            "t": round(time.monotonic() - self._t0, 2),
            "kind": "freeze",
            "cut": cut,
            "frozen_secs": round(self._frozen_samples / self._sample_rate, 2),
            "tail_secs": round(len(chunk) / self._sample_rate, 2),
            "voiced_secs": round(len(voiced) / self._sample_rate, 2),
            "secs": round(t_decode, 3),
            "text": chunk_text,
        })
        log.debug(
            "Froze %.1fs of audio in %.1fs (frozen text now %d chars)",
            len(chunk) / self._sample_rate, t_decode, len(self._frozen_raw),
        )

    def _transcribe_and_apply(
        self, min_seconds: float = 1.0, final: bool = False, pre=None,
    ) -> None:
        """Get audio, transcribe the un-frozen tail, apply correction.

        Incremental finalization: audio before _frozen_samples was already
        beam-decoded and frozen, so every pass — including the final one —
        only decodes the tail. Long dictations finalize in O(tail), not
        O(recording).
        """
        recorder = self._recorder
        # Asked before the audio is read, which then goes past the pause.
        awaited = not final and self._on_settled is not None and self._pause_at is not None
        if final:
            # Only the snapshot passed to stop(): the recorder may be on the
            # next dictation already.
            audio = self._final_audio
        elif recorder is not None:
            audio = recorder.get_audio_so_far()
        else:
            return  # recorder released, nothing to do

        if audio is None:
            return
        if awaited:
            min_seconds = 0.0
        if len(audio) < self._sample_rate * min_seconds:
            return

        tail = audio[self._frozen_samples:]
        if not final and len(tail) < self._sample_rate * min_seconds:
            return  # not enough new audio since the last freeze

        # Freeze: cut the tail at a speech pause and beam-decode ONLY that
        # chunk (its text is never decoded again).
        # A pause the recorder reported is frozen even under backpressure:
        # it shrinks every later decode, the stop-time one included.
        paused = not final and self._pause_at is not None
        cut = None if final else self._pause_cut(len(tail))
        reason = "pause"
        if cut is None and not final:
            grown_secs = (len(audio) - self._last_decode_end) / self._sample_rate
            if not awaited and grown_secs < max(
                    0 if paused else min_seconds, self._last_decode_secs):
                return  # backpressure: don't decode faster than we can keep up
            if self._said_nothing_new(audio):
                return
            cut, reason = self._long_tail_cut(tail), "long"
        if cut is not None:
            with self._freeze_lock:
                # Stop may have won the race for the lock and already
                # finalized from the current boundary.
                if not self._stop_event.is_set():
                    self._freeze_pending_end = self._frozen_samples + cut
                    try:
                        self._freeze_chunk(audio, tail[:cut], reason)
                    finally:
                        self._freeze_pending_end = None
            # What is shown usually goes further than the cut: leave it to the
            # next interim. Not when it stops short of it (a slow machine, or
            # nothing shown yet), nor when no interim follows until something
            # is said.
            if (self._shown_samples < self._frozen_samples
                    or reason == "pause" and self._said_nothing_new(audio)):
                self._process_and_display(
                    self._frozen_raw, audio[:self._frozen_samples], final=False)
            return

        tail_text = ""
        tail_segments: list[dict] = []
        t0 = time.monotonic()
        voiced = self._voiced(audio, self._frozen_samples, len(audio), final)
        if final and self._frozen_samples and self._quiet_after(
                audio, self._frozen_samples, len(audio), final):
            voiced = voiced[:0]     # all of it was said before the last freeze
        # The final pass decodes ANY remaining speech (a clipped last word
        # must not be dropped); interim passes skip sub-0.3s tails. Silent
        # stop-tail audio is never decoded (it would come back hallucinated).
        if len(voiced) > (0 if final else self._sample_rate * 0.3):
            try:
                if pre is not None and pre[0] == self._frozen_samples:
                    result = pre[1]  # decoded in parallel with the last freeze
                elif final:
                    if self._drafts_are_final and self._frozen_raw.endswith(_SENTENCE_END):
                        self._start_across(audio, self._frozen_samples)
                    result = self._decode_final(audio, voiced)
                # Without a VAD (the server) no later stop can trust a settled
                # decode (see _quiet_after): a draft will do.
                elif (paused and speech_of(self._recorder) is not None
                        or self._drafts_are_final):
                    result = self._settle(audio, voiced)
                    if result is None:
                        return
                else:
                    result = self._decoder.decode(voiced, final=False, bias=self._tail_bias())
            except Exception:
                # Decode FAILED (timeout/crash) — this is not silence. Never
                # advance the freeze boundary or char-diff against a partial
                # transcript; on final, commit what is already on screen.
                log.exception("Streaming transcription failed")
                if final:
                    self.raw_final_text = ""
                    self.final_latency = {
                        "audio_secs": round(len(audio) / self._sample_rate, 2),
                        "frozen_secs": round(self._frozen_samples / self._sample_rate, 2),
                        "tail_secs": round(len(tail) / self._sample_rate, 2),
                        "transcribe": round(time.monotonic() - t0, 3),
                        "decode_failed": True,
                    }
                    if self._frozen_raw and not self.interim_text.strip():
                        # The frozen part decoded fine and was never shown
                        # (freezes skip the display): it is the result.
                        self.raw_final_text = self._frozen_raw
                        self.final_segments = list(self._frozen_segments)
                        self._process_and_display(self._frozen_raw, audio, final=True)
                    else:
                        self._commit_interim_on_final()
                return
            tail_text = result.text
            tail_segments = list(result.segments)
        t_transcribe = time.monotonic() - t0
        self._last_decode_end = len(audio)
        self._last_decode_secs = t_transcribe

        self.trace.append({
            "t": round(time.monotonic() - self._t0, 2),
            "kind": "final" if final else "interim",
            "frozen_secs": round(self._frozen_samples / self._sample_rate, 2),
            "tail_secs": round(len(tail) / self._sample_rate, 2),
            "voiced_secs": round(len(voiced) / self._sample_rate, 2),
            "secs": round(t_transcribe, 3),
            "text": tail_text,
        })

        if final:
            raw = self._join(audio, self._frozen_samples, self._frozen_raw, tail_text, final)
        else:
            raw = _join_text(self._frozen_raw, tail_text)
            self._any_words = self._any_words or bool(raw.strip())
            self._wordless_end = 0 if self._any_words else len(audio)

        # A slow interim decode can complete AFTER the user pressed stop
        # (observed: 29s under CPU contention). Applying it would overwrite
        # the preedit with stale partial text moments before the final
        # commit rewrites it again — discard it. Freeze bookkeeping above
        # is kept: it is beam-quality and shrinks the final tail.
        if not final and self._stop_event.is_set():
            return
        # An interim pass that decoded nothing must not touch the display:
        # rewriting to frozen-only text would visibly delete the un-frozen
        # words the previous pass just showed (transient decoder flake).
        if not final and not tail_text:
            return

        if final:
            self.raw_final_text = raw
            self.final_segments = self._frozen_segments + tail_segments
            self.final_latency = {
                "audio_secs": round(len(audio) / self._sample_rate, 2),
                "frozen_secs": round(self._frozen_samples / self._sample_rate, 2),
                "tail_secs": round(len(tail) / self._sample_rate, 2),
                "transcribe": round(t_transcribe, 3),
            }
            speech = self._final_speech
            more, known = self._draft_goes_on() if not tail_text else (False, 0)
            if (not tail_text and len(voiced) and (raw or self.interim_text)
                    and speech is not None and speech.heard
                    and not speech.silent_after(known, len(audio))):
                # Something was said after all that was understood so far: lost,
                # unless decoded again.
                self.final_latency["decode_failed"] = True
            if not raw or more and len(voiced):
                # The final pass produced nothing (for what follows the last
                # freeze). If we already have interim text (e.g. the final
                # transcription timed out on a long dictation), commit that
                # instead of silently dropping it.
                self._commit_interim_on_final()
                return

        self._process_and_display(raw, audio, final)

    def _draft_goes_on(self) -> tuple[bool, int]:
        """Whether the last draft has the frozen words and more after them, and
        how many samples were understood by it and the freezes. One that says
        something else than the frozen text is the poorer of the two."""
        with self._pipeline_lock:
            frozen = _letters(self._pipeline(self._frozen_raw).text) if self._frozen_raw else ""
        draft = _letters(self.interim_text)
        if not draft.startswith(frozen):
            return False, self._frozen_samples
        return (len(draft) > len(frozen) and self._shown_samples > self._frozen_samples,
                max(self._shown_samples, self._frozen_samples))

    def _process_and_display(self, raw: str, audio: np.ndarray, final: bool) -> None:
        if not raw:
            return
        t1 = time.monotonic()
        context = (self._final_context() if final and self._final_context is not None
                   else contextlib.nullcontext())
        with self._pipeline_lock, context:
            if self._cancelled or (not final and self._stop_event.is_set()):
                return
            processed = self._pipeline(raw, final=final)
        text, abort = processed.text, processed.abort
        if final:
            self.final_latency["pipeline"] = round(time.monotonic() - t1, 3)
            if "postcorrect" in processed.timings:
                self.final_latency["postcorrect"] = processed.timings["postcorrect"]
        prior_busy = not final and not all(e.is_set() for e in self._after)
        with self._typing if final else contextlib.nullcontext(), self._apply_lock:
            # Re-check under the lock: the final pass may have committed while
            # this interim was decoding, or the dictation was cancelled.
            if self._cancelled or (not final and self._stop_event.is_set()):
                return
            if abort:
                # A voice command wiped the utterance — discard frozen text
                # too, or the next pass would resurrect it.
                self._frozen_raw = ""
                self._frozen_segments = []
                self._frozen_samples = len(audio)
                # A superseded session must not touch the typer on the final
                # path (would corrupt the newer session's output).
                if final:
                    self._result = ""
                    if not self._claim_final():
                        return
                if prior_busy:      # nothing of this one is shown yet
                    self._display.latest = ""
                else:
                    self._display.clear()
                return
            if prior_busy:
                # The previous dictation is still typing: show nothing yet.
                if text:
                    self._display.latest, self._shown_samples = text, len(audio)
                if self._on_interim and text:
                    try:
                        self._on_interim(text)
                    except Exception:
                        log.debug("on_interim callback failed", exc_info=True)
                return

            if text:
                prev = self.interim_text
                self._apply_correction(text, final=final)
                self._shown_samples = len(audio)
                # The decoded text, not what the typer kept: a keystroke typer
                # skips revisions it cannot append, and the bubble must still move.
                if not final and self._on_interim and text != prev:
                    try:
                        self._on_interim(text)
                    except Exception:
                        log.debug("on_interim callback failed", exc_info=True)
            elif final:
                # Processing removed the whole utterance ("Um."): take back
                # the interim words, nothing stays typed.
                self._result = ""
                if self._claim_final():
                    self._display.clear()

    def _commit_interim_on_final(self) -> None:
        """Commit whatever interim text we have when the final pass yields none."""
        with self._typing, self._apply_lock:
            if self._cancelled:
                return
            if self._display.best:      # all of it, for the history and paste-last
                self._result = self._display.best
            if self._claim_final():
                try:
                    self._display.commit_preview()
                except Exception as e:  # noqa: BLE001 — the text is kept: _result
                    self.delivery_failed = True
                    log.error("Could not type the last draft (%s)", type(e).__name__)
                if (self._display.text != self._display.best or self._display.incomplete
                        or self._display.uncertain):
                    self.delivery_failed = True     # not all of it is on screen

    def _apply_correction(self, new_text: str, final: bool = False) -> None:
        # A superseded or cancelled session must emit no typer output on the
        # final path.
        if final and not self._claim_final():
            log.debug("Final output suppressed: session superseded or cancelled")
            if not self._cancelled:
                self._result = new_text
            return
        if final:
            self._result = new_text
            try:
                self._display.apply(new_text, final=True)
            except Exception:
                # Decoded but not (fully) typed: the text is kept (history,
                # paste-last); nothing replays it on its own.
                self.delivery_failed = True
                raise
            if self._display.incomplete or self._display.uncertain:
                self.delivery_failed = True
            return
        self._display.apply(new_text, final=final)
