"""Where streaming transcription gets its samples from.

`StreamingSession` never cared *how* audio was captured — it only ever touched
three members of the recorder it was handed: the sample rate, a speech-pause
hook, and "give me everything captured so far". `AudioSource` names that trio,
so the streaming machinery is no longer tied to a microphone.

Two implementations satisfy it:

- `voiceio.recorder.AudioRecorder` — pulls from a sound device (desktop).
  It already matched this shape; nothing about it changed.
- `PushAudioSource` — the inverse: samples are *pushed in* from somewhere
  else. A WebSocket feeding PCM from a phone, a WAV file in a test, an
  upstream service. Needs no audio hardware, so it imports on a headless
  server where `sounddevice` cannot even load.

Keeping this protocol in its own module (rather than importing `AudioRecorder`
for the type) is what lets `voiceio.streaming` be imported with no audio stack
present at all.
"""
from __future__ import annotations

import threading
from typing import Callable, Protocol, runtime_checkable

import numpy as np

__all__ = ["AudioSource", "PushAudioSource", "SpeechSpans", "pcm16_to_float32", "speech_of"]

# The only sample rate Whisper accepts. Everything upstream resamples to it.
SAMPLE_RATE = 16000


@runtime_checkable
class AudioSource(Protocol):
    """The audio surface `StreamingSession` actually uses."""

    sample_rate: int

    def get_audio_so_far(self) -> np.ndarray | None:
        """Everything captured this session as float32 mono, or None if
        nothing has arrived yet."""
        ...

    def set_on_speech_pause(self, callback: Callable[[], None] | None) -> None:
        """Install (or clear, with None) the hook fired when the speaker
        pauses. A source with no voice-activity detection may never call it —
        the streaming worker also wakes on a timer, so pauses only make interim
        results *sooner*, they are never required for correctness."""
        ...

    # Optional: `speech_spans() -> SpeechSpans`, where a VAD heard speech so
    # far (see speech_of). Without it every sample is decoded.


# Kept after the last speech the VAD heard, so a word's soft ending (which
# the VAD scores below threshold) is not clipped. faster-whisper's own VAD
# pads speech by the same 400 ms.
SPEECH_TAIL_PAD_SECS = 0.4


class SpeechSpans:
    """Where a recording's VAD heard speech, and where the user pressed stop,
    in samples of that recording.

    A stop with a tail (audio.input_latency_ms, hotkey.release_tail_ms) keeps
    recording after the press, for audio still on its way. When none comes,
    that tail is silence, and Whisper or Parakeet given silence still write
    something: the prompt they were conditioned on, "Thank you for watching."
    or "Yeah." So the tail is trimmed (`voiced_end`): everything before the
    press is decoded as it always was. Without a press (an immediate stop, an
    auto-stop, a pass while recording) nothing is trimmed. Audio the VAD has
    not judged counts as speech, and a recording in which it heard no speech
    at all is decoded whole: the VAD can miss a quiet speaker or a low-gain
    mic.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, unchecked: int = 0) -> None:
        self.sample_rate = sample_rate
        self.heard = False
        # Sample position of the stop press that began the tail; None while
        # no stop is pending (nothing is trimmed then).
        self.press: int | None = None
        # Audio before `unchecked` was never run through the VAD (the
        # recorder's pre-buffer): treated as speech.
        self._spans: list[list[int]] = [[0, unchecked]] if unchecked > 0 else []
        self._checked = unchecked   # samples the VAD has judged

    def mark(self, start: int, end: int, speech: bool) -> None:
        """The VAD judged samples [start, end)."""
        self._checked = max(self._checked, end)
        if not speech:
            return
        self.heard = True
        if self._spans and self._spans[-1][1] >= start:
            self._spans[-1][1] = max(self._spans[-1][1], end)
        else:
            self._spans.append([start, end])

    def copy(self) -> SpeechSpans:
        other = SpeechSpans(self.sample_rate)
        other.heard, other.press, other._checked = self.heard, self.press, self._checked
        other._spans = [list(s) for s in self._spans]
        return other

    def silent_after(self, at: int, end: int) -> bool:
        """The VAD judged everything up to `end` and heard no speech from
        `at` on (speech still going on at `at` counts as heard)."""
        return (self.heard and self._checked >= end
                and not (self._spans and self._spans[-1][1] > at))

    def padded(self, at: int, end: int) -> bool:
        """Audio up to `at` has all of the last word's soft ending that audio
        up to `end` has (see SPEECH_TAIL_PAD_SECS)."""
        last = self._spans[-1][1] if self._spans else 0
        return at - last >= min(int(SPEECH_TAIL_PAD_SECS * self.sample_rate), end - last)

    def voiced_end(self, start: int, end: int) -> int:
        """Where decoding [start, end) may stop. Audio before the press is
        always kept; after it, only up to a pad past the last speech (a word
        ending just before the press keeps its pad too). A tail with no
        speech ends the decode at the press, and a span wholly inside the
        tail with no speech decodes to nothing; a tail no longer than the
        pad (hold mode's default release tail) is kept whole. Without a
        press, or with no speech heard at all, [start, end) is kept whole."""
        pad = int(SPEECH_TAIL_PAD_SECS * self.sample_rate)
        press = self.press
        if (press is None or end - press <= pad or not self.heard
                or self._checked < end):   # unjudged audio counts as speech
            return end
        limit = press
        for s, e in reversed(self._spans):
            if s < end:
                # A span that starts in the tail (after a freeze cut there)
                # and holds no speech decodes to nothing, pad or not.
                if e > start or start < press:
                    limit = max(press, min(e, end) + pad)
                break
        return max(start, min(end, limit))


def speech_of(source: object) -> SpeechSpans | None:
    """The source's speech spans so far, if it has a VAD (optional member:
    `AudioRecorder` has one, `PushAudioSource` doesn't)."""
    get = getattr(source, "speech_spans", None)
    spans = get() if callable(get) else None
    return spans if isinstance(spans, SpeechSpans) else None


class AudioBuffer:
    """Growable mono float32 buffer: O(1) amortized append, O(1) read.

    `view()` returns the samples so far without copying. Appends never move
    data a previous view points at (growth allocates a new array; the old
    view keeps the old one alive), so a reader can decode a view while the
    audio callback keeps writing. Not thread-safe by itself; callers lock.
    """

    def __init__(self, initial_samples: int = SAMPLE_RATE * 60,
                 max_samples: int | None = None):
        self._initial = max(1, initial_samples)
        # Growth never allocates past this (a caller that caps its length
        # gets no doubling to twice the cap); appends past it still fit.
        self._max = max_samples
        self._buf = np.empty(self._initial, dtype=np.float32)
        self._n = 0

    def __len__(self) -> int:
        return self._n

    def append(self, samples: np.ndarray) -> None:
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        end = self._n + len(samples)
        if end > len(self._buf):
            size = max(end, 2 * len(self._buf))
            if self._max is not None:
                size = max(end, min(size, self._max))
            grown = np.empty(size, dtype=np.float32)
            grown[:self._n] = self._buf[:self._n]
            self._buf = grown
        self._buf[self._n:end] = samples
        self._n = end

    def view(self) -> np.ndarray:
        return self._buf[:self._n]

    def clear(self) -> None:
        self._n = 0
        # Fresh array: a view handed out earlier must not see overwrites. At
        # the initial size: a long take's grown buffer is not kept for good.
        self._buf = np.empty(self._initial, dtype=np.float32)


def pcm16_to_float32(data: bytes) -> np.ndarray:
    """Signed 16-bit little-endian PCM → float32 in [-1, 1).

    Divides by 32768 rather than 32767: it is the exact inverse of the scaling
    every encoder uses, so a round-trip is bit-exact and -32768 cannot overflow
    past -1.0.
    """
    if len(data) % 2:  # a frame split across two WebSocket messages
        data = data[:-1]
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


class PauseDetector:
    """Speech-pause events from energy alone, for sources without a VAD.

    A pause is half a second below a fifth of the recent speaking level after
    some speech — what the streaming session needs to decode at the natural
    break (and to speculate the final pass there) instead of on its timer.
    Relative to the speaker's own level, so microphone gain doesn't matter.
    """

    FRAME_SECS = 0.03
    PAUSE_SECS = 0.5
    RATIO = 0.2
    FLOOR = 1e-3            # below this nothing is speech, however quiet the room
    DECAY = 0.998           # per frame: the level forgets over ~15s

    def __init__(self, sample_rate: int = SAMPLE_RATE) -> None:
        self._frame = int(self.FRAME_SECS * sample_rate)
        self._pause_frames = int(self.PAUSE_SECS / self.FRAME_SECS)
        self._pending = np.zeros(0, dtype=np.float32)
        self._level = 0.0
        self._quiet = 0
        self._spoke = False

    def push(self, samples: np.ndarray) -> bool:
        """Feed audio; True when a pause has just begun."""
        data = np.concatenate([self._pending, samples]) if len(self._pending) else samples
        n = len(data) // self._frame
        self._pending = data[n * self._frame:]
        fired = False
        for frame in data[:n * self._frame].reshape(n, self._frame) if n else ():
            rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
            self._level = max(rms, self._level * self.DECAY)
            if rms > max(self.FLOOR, self.RATIO * self._level):
                self._quiet, self._spoke = 0, True
                continue
            self._quiet += 1
            if self._spoke and self._quiet == self._pause_frames:
                self._spoke, fired = False, True
        return fired


class PushAudioSource:
    """An `AudioSource` fed from outside, instead of pulling from a device.

    Thread-safe by design: the producer (a WebSocket read loop) and the
    consumer (the streaming worker thread) run concurrently and neither may
    block the other for long. Chunks are appended to a list under a lock and
    only concatenated when actually read, so `feed()` stays O(1) and the
    per-second interim decode pays the copy.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, *, detect_pauses: bool = True) -> None:
        self.sample_rate = sample_rate
        self._buffer = AudioBuffer(sample_rate * 60)
        self._pauses = PauseDetector(sample_rate) if detect_pauses else None
        self._lock = threading.Lock()
        self._on_speech_pause: Callable[[], None] | None = None
        self._closed = False
        # A 16-bit sample split across two network frames: its first byte
        # waits here. Dropping it would shift every later sample by one byte
        # and turn the rest of the stream into noise.
        self._carry = b""

    # ── producer side ────────────────────────────────────────────────────
    def feed(self, chunk: np.ndarray | bytes) -> int:
        """Append audio. Accepts raw PCM16-LE bytes or a float32 array.

        Returns the total sample count so far, so a caller can enforce a
        duration cap without reaching into the buffer.
        """
        if isinstance(chunk, (bytes, bytearray, memoryview)):
            data = self._carry + bytes(chunk)
            cut = len(data) - len(data) % 2
            self._carry = data[cut:]
            samples = pcm16_to_float32(data[:cut])
        else:
            samples = np.asarray(chunk, dtype=np.float32)
        if samples.ndim > 1:  # interleaved stereo → mono
            samples = samples.mean(axis=1, dtype=np.float32)
        with self._lock:
            if len(samples) and not self._closed:
                self._buffer.append(samples)
            total = len(self._buffer)
        if self._pauses is not None and len(samples) and self._pauses.push(samples):
            self.notify_speech_pause()
        return total

    def notify_speech_pause(self) -> None:
        """Tell the consumer a pause happened, so it can decode now rather
        than waiting out its timer. Safe to call when nobody is listening."""
        callback = self._on_speech_pause
        if callback is not None:
            callback()

    def close(self) -> None:
        """Refuse further audio. Already-buffered samples stay readable so the
        final decode still sees the complete utterance."""
        with self._lock:
            self._closed = True

    # ── consumer side (the AudioSource protocol) ─────────────────────────
    def get_audio_so_far(self) -> np.ndarray | None:
        with self._lock:
            return self._buffer.view() if len(self._buffer) else None

    def set_on_speech_pause(self, callback: Callable[[], None] | None) -> None:
        with self._lock:
            self._on_speech_pause = callback

    def clear_on_speech_pause(self, callback: Callable[[], None]) -> None:
        """Clear the speech pause callback only if ``callback`` is still installed."""
        with self._lock:
            if self._on_speech_pause == callback:
                self._on_speech_pause = None

    # ── introspection ────────────────────────────────────────────────────
    @property
    def duration_secs(self) -> float:
        with self._lock:
            return len(self._buffer) / self.sample_rate

    @property
    def n_samples(self) -> int:
        with self._lock:
            return len(self._buffer)
