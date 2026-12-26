"""A hands-free conversation: audio in, one text per turn out, no button.

`Conversation` finds where each turn starts and ends in a stream of audio. It
knows nothing of sockets (app.py) and measures silence in received audio, not
on the wall clock, so it is as testable as a parser. What it adds to a
dictation is only the turn: each one is a `StreamingSession` of its own, whose
decode at a pause is the final text too if nothing more is said. The voice says
when a turn is over (turn_voice.py), and the text where that can't
(turn_end.py).
"""
from __future__ import annotations

import json
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Iterable

import numpy as np

from voiceio.audio_source import PushAudioSource, SpeechSpans, pcm16_to_float32
from voiceio.privacy import describe_transcript
from voiceio.server.config import SAMPLE_RATE
from voiceio.server.turn_end import Kind, turn_kind
from voiceio.server.turn_voice import LANGUAGES, voice_kind

__all__ = ["Conversation"]

log = logging.getLogger("voiceio.server")

WINDOW = 512            # samples the VAD judges at a time (32 ms)
STARTS_AFTER = 3        # windows of speech in a row: a click is not a turn
BEFORE_SPEECH = 16      # windows kept from before the first word (0.5 s)
# The text is asked for this long after the last speech. Earlier, and the
# decode would miss the soft end of the last word (SPEECH_TAIL_PAD_SECS) and
# not count as final.
PAUSE_SECS = 0.4
# With that, a long turn is cut 0.3 s after the last speech, as in a dictation.
PAUSE_BACKOFF_SECS = 0.1
NO_AUDIO_SECS = 10.0    # a turn whose audio stops coming is dropped
GAP_SECS = 1.0          # between turns: what came before a gap is forgotten
MAX_UNFINISHED = 4      # ended turns still without a final (see `behind`)

# Seconds of silence that end a turn, and what a client may set them to.
WAITS = {"finished": 0.5, "unclear": 0.7, "trailing": 2.0}
WAIT_LIMITS = {"finished": (0.4, 2.0), "unclear": (0.4, 2.0), "trailing": (0.4, 5.0)}


class _TurnAudio(PushAudioSource):
    """One turn's audio and where the VAD heard speech in it."""

    def __init__(self) -> None:
        super().__init__(SAMPLE_RATE, detect_pauses=False)
        self._speech = SpeechSpans(SAMPLE_RATE)

    def add(self, window: np.ndarray, speech: bool) -> None:
        end = self.feed(window)
        with self._lock:
            self._speech.mark(end - len(window), end, speech)

    def speech_spans(self) -> SpeechSpans:
        with self._lock:
            return self._speech.copy()


def _fields(message: str) -> dict | None:
    try:
        fields = json.loads(message)
    except (ValueError, RecursionError):
        return None
    return fields if isinstance(fields, dict) else None


class _Turn:
    def __init__(self, number: int, waits: dict[str, float], language: str, voice) -> None:
        self.number = number
        self.waits = waits
        self.language = language
        self.audio = _TurnAudio()
        self.session = None
        self.last_speech = 0            # samples up to the end of the last speech
        self.paused = False             # the text was asked for since then
        self.voice = voice              # a VoiceStream, or None
        self.text_kind: Kind | None = None      # None until the decoder answers
        self.maybe_ended = False
        self.discarded = False
        self.why = ""                   # why it was cut short, if it was
        self.ended_at = 0.0
        self.text = ""
        self.failed = False             # the text is only what was decoded before

    def add(self, window: np.ndarray, speech: bool) -> None:
        self.audio.add(window, speech)
        if self.voice is not None:
            self.voice.add(window)

    @property
    def quiet_secs(self) -> float:
        return (self.audio.n_samples - self.last_speech) / SAMPLE_RATE

    @property
    def kind(self) -> Kind | None:
        """How the turn sounds by now. None: nobody has said yet."""
        # Being cut off is worse than waiting: an "and" at the end of the text
        # holds the turn open whatever the voice says.
        if self.voice is not None and self.text_kind != "trailing":
            return voice_kind(self.voice.score())
        return self.text_kind


class Conversation:
    """Every method is called on one thread. `emit(message)` gets each message
    for the client. The decoder works on threads of its own: `run(fn)` calls
    fn on one that may block, one call at a time and in order, and
    `post(fn)` brings its result back to the conversation's thread.

    `new_session(source, on_interim, on_settled)` makes a `StreamingSession`
    and `voice()` a `VoiceStream`, or None to go by the text alone;
    `commit(audio, text, raw, failed)` runs after each final. `finish_ended`:
    turns that ended are decoded and committed even if the client has left.
    """

    def __init__(self, new_session: Callable, vad, emit: Callable[[dict], None], *,
                 post: Callable[[Callable], None], run: Callable[[Callable], None],
                 commit: Callable, voice: Callable = lambda: None, language: str = "en", max_secs: float = 120.0,
                 finish_ended: bool = False,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._new_session = new_session
        self._vad = vad
        self._emit = emit
        self._post = post
        self._run = run
        self._commit = commit
        self._new_voice = voice
        self._finish_ended = finish_ended
        self._max_samples = int(max_secs * SAMPLE_RATE)
        self._max_secs = max_secs
        self._clock = clock
        # For the next turn: a setting never changes under a sentence.
        self._waits = dict(WAITS)
        self._language = language

        self._carry = b""       # half a sample, or part of a window, so far
        self._received = 0      # samples judged since the start
        self._heard_at = clock()
        self._turns = 0
        self._turn: _Turn | None = None
        self._ending: list[_Turn] = []      # ended, final not sent yet
        self._speaking = 0      # windows of speech in a row, up to now
        self._before: deque[tuple[np.ndarray, bool]] = deque(
            maxlen=BEFORE_SPEECH + STARTS_AFTER)

    # ── from the client ──────────────────────────────────────────────────
    def feed(self, data: bytes) -> None:
        """Audio: 16 kHz mono s16le, any number of bytes."""
        now = self._clock()
        if self._turn is None and now - self._heard_at > GAP_SECS:
            self._forget()
            self._take_carry()
        self._heard_at = now
        data = self._carry + data
        size = WINDOW * 2
        whole = len(data) - len(data) % size
        self._carry = data[whole:]
        for i in range(0, whole, size):
            self._window(pcm16_to_float32(data[i:i + size]))

    def _take_carry(self) -> bytes:
        """The audio short of a window. Half a sample stays: the rest of it comes."""
        whole = len(self._carry) - len(self._carry) % 2
        taken, self._carry = self._carry[:whole], self._carry[whole:]
        self._received += whole // 2
        return taken

    def control(self, message: str) -> None:
        """A JSON message: config, end_turn or discard."""
        fields = _fields(message)
        kind = fields.get("type") if fields else None
        if kind == "config":
            try:
                self._configure(fields)
            except ValueError as e:
                self._emit({"type": "error", "code": "bad_config", "error": str(e)})
        elif kind == "end_turn":
            last = pcm16_to_float32(self._take_carry())     # it was sent before this
            if self._turn is not None:
                if len(last):
                    self._turn.add(last, self._vad.is_speech(
                        np.pad(last, (0, WINDOW - len(last)))))
                self._end()
            elif all(turn.discarded for turn in self._ending):
                # Nothing was heard, and no final is coming: say so, someone waits.
                self._forget()
                self._turns += 1
                self._emit({"type": "dropped", "turn": self._turns})
        elif kind == "discard":
            self._discard()
        else:
            self._emit({"type": "error", "code": "bad_message",
                        "error": "expected JSON with type config, end_turn or discard"})

    def _configure(self, fields: dict) -> None:
        waits, language = self._waits, self._language
        if fields.get("end_of_turn") is not None:
            given = fields["end_of_turn"]
            if not isinstance(given, dict) or set(given) - set(WAITS):
                raise ValueError("end_of_turn takes finished, unclear and trailing")
            waits = dict(WAITS)
            for name, secs in given.items():
                low, high = WAIT_LIMITS[name]
                if (isinstance(secs, bool) or not isinstance(secs, (int, float))
                        or not low <= secs <= high):    # NaN neither
                    raise ValueError(f"end_of_turn.{name} must be {low:g} to {high:g} seconds")
                waits[name] = float(secs)
        if fields.get("language") is not None:
            language = fields["language"]
            if (not isinstance(language, str) or language == "auto"
                    or not re.fullmatch(r"[A-Za-z]{2,3}([-_][A-Za-z0-9]{2,8}){0,3}", language)):
                raise ValueError('language must be a code such as "en" (there is no "auto")')
        self._waits, self._language = waits, language

    def _discard(self) -> None:
        """Drop the current turn, or else the final still on its way."""
        if self._turn is not None:
            turn, self._turn = self._turn, None
            self._forget()
            self._take_carry()
        elif self._ending:
            turn = self._ending[-1]
        else:
            return
        turn.discarded = True
        turn.session.cancel()

    # ── from the clock ───────────────────────────────────────────────────
    def check_in(self) -> float | None:
        """Seconds until check() has something to do, or None."""
        if self._turn is None:
            return None
        return self._heard_at + NO_AUDIO_SECS - self._clock()

    def check(self) -> None:
        """Drop a turn whose audio stopped coming: what was said is unknown.
        Between turns, no audio is the normal state."""
        due = self.check_in()
        if due is not None and due <= 0:
            number = self._turn.number
            self._discard()
            self._emit({"type": "dropped", "turn": number})

    @property
    def behind(self) -> bool:
        """The decoder can't keep up with the turns: take no more audio."""
        return len(self._ending) >= MAX_UNFINISHED

    def close(self, unread: Iterable[str] = ()) -> None:
        """The client is gone: no finals for nobody. `unread`: its messages that
        control() has not had yet. What it wanted dropped is dropped: the last
        turn, though it may have meant words after that, which nobody judges now."""
        for message in unread:
            if (_fields(message) or {}).get("type") == "discard":
                self._discard()
        if self._turn is not None:
            self._discard()
        for turn in () if self._finish_ended else self._ending:
            turn.discarded = True
            turn.session.cancel()

    # ── turns ────────────────────────────────────────────────────────────
    def _forget(self) -> None:
        """Each turn starts clean."""
        self._before.clear()
        self._speaking = 0
        self._vad.reset()

    def _window(self, window: np.ndarray) -> None:
        speech = self._vad.is_speech(window)
        self._received += len(window)
        self._speaking = self._speaking + 1 if speech else 0
        turn = self._turn
        if turn is None:
            self._before.append((window, speech))
            if self._speaking >= STARTS_AFTER:
                self._start()
            return
        turn.add(window, speech)
        if self._speaking >= STARTS_AFTER:
            self._spoke(turn)
        if turn.audio.n_samples >= self._max_samples:
            self._end(f"audio passed the {self._max_secs:g} s limit")
        elif not turn.paused and turn.quiet_secs >= PAUSE_SECS:
            turn.paused = True
            turn.audio.notify_speech_pause()    # answered by _settled
        self._end_if_quiet(turn)

    def _start(self) -> None:
        self._turns += 1
        heard = re.split(r"[-_]", self._language.lower())[0] in LANGUAGES
        turn = _Turn(self._turns, self._waits, self._language, self._new_voice() if heard else None)

        def on_interim(text: str) -> None:
            self._post(lambda: self._partial(turn, text))

        def on_settled(raw: str | None, text: str, at: int) -> None:
            self._post(lambda: self._settled(turn, raw, text, at))

        turn.session = self._new_session(turn.audio, on_interim, on_settled)
        for window, speech in self._before:
            turn.add(window, speech)
        self._before.clear()
        turn.last_speech = turn.audio.n_samples
        self._turn = turn
        began = self._received - self._speaking * WINDOW
        self._emit({"type": "speech_start", "turn": turn.number,
                    "at": round(began / SAMPLE_RATE, 2)})
        turn.session.start()

    def _spoke(self, turn: _Turn) -> None:
        turn.last_speech = turn.audio.n_samples
        turn.paused, turn.text_kind = False, None
        if turn.maybe_ended:
            turn.maybe_ended = False
            self._emit({"type": "resumed", "turn": turn.number})

    def _partial(self, turn: _Turn, text: str) -> None:
        if turn is self._turn:
            self._emit({"type": "partial", "turn": turn.number, "text": text})

    def _settled(self, turn: _Turn, raw: str | None, text: str, at: int) -> None:
        """The decoder's text of everything said before the pause at `at`."""
        if turn is not self._turn or at < turn.last_speech:
            return      # over, or more was said since
        turn.text_kind = turn_kind(raw or "", turn.language)
        if raw:
            turn.maybe_ended = True
            kind = turn.kind
            self._emit({"type": "maybe_end", "turn": turn.number, "text": text, "kind": kind,
                        "ends_in": round(max(0.0, turn.waits[kind] - turn.quiet_secs), 2)})
        self._end_if_quiet(turn)

    def _end_if_quiet(self, turn: _Turn) -> None:
        if turn is not self._turn or self._speaking:    # maybe a word begins right now
            return
        if turn.quiet_secs < min(turn.waits.values()):
            return
        # Without an answer yet, the longest wait ends the turn all the same.
        kind = turn.kind
        if turn.quiet_secs >= (max(turn.waits.values()) if kind is None else turn.waits[kind]):
            self._end()

    def _end(self, why: str = "") -> None:
        turn, self._turn = self._turn, None
        self._forget()
        turn.why = why
        turn.ended_at = self._clock()
        turn.session.detach()
        self._ending.append(turn)
        self._emit({"type": "end_of_turn", "turn": turn.number})
        self._run(lambda: self._finish(turn))

    def _finish(self, turn: _Turn) -> None:
        """On the thread that may block. The decode at the pause usually is the
        final one, and there is nothing left to do."""
        try:
            turn.text = turn.session.stop(turn.audio.get_audio_so_far(),
                                          turn.audio.speech_spans())
            turn.failed = bool(turn.session.final_latency.get("decode_failed"))
        except Exception:  # noqa: BLE001 — a turn always gets its final
            log.exception("conversation: finalization failed")
            turn.text, turn.failed = turn.session.interim_text, True
        self._post(lambda: self._final(turn))

    def _final(self, turn: _Turn) -> None:
        if turn in self._ending:
            self._ending.remove(turn)
        if turn.discarded:
            return
        ms = round((self._clock() - turn.ended_at) * 1000)
        self._emit({"type": "final", "turn": turn.number, "text": turn.text, "ms": ms,
                    "cut_short": bool(turn.why), **({"why": turn.why} if turn.why else {}),
                    **({"failed": True} if turn.failed else {})})
        log.info("conversation: %.1fs turn → %dms: %s%s", turn.audio.duration_secs, ms,
                 describe_transcript(turn.text), " (decode failed)" if turn.failed else "")
        if turn.text:   # after the reply, as for every dictation
            self._run(lambda: self._commit(turn.audio.get_audio_so_far(), turn.text,
                                           turn.session.raw_final_text or "", turn.failed))
