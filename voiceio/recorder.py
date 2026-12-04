"""Audio capture with pre-buffer ring to prevent clipping."""
from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Callable

import numpy as np

from voiceio.audio_source import AudioBuffer, SpeechSpans
from voiceio.platform import LazySounddevice

if TYPE_CHECKING:
    from voiceio.config import AudioConfig
    from voiceio.vad import VadBackend

log = logging.getLogger(__name__)
sd = LazySounddevice()

# Peak amplitude below this is treated as no signal at all (a muted mic emits
# exact zeros; a working mic's "silence" still noises above ~1e-4). Matches the
# floor in has_signal(). Used only to detect a dead mic, never speech vs pause.
_SIGNAL_FLOOR = 1e-4
# A stream that delivered real audio and then this long of exact zeros has
# died under us (after a suspend/resume PipeWire can re-route the capture
# node mid-recording): reopen it rather than record silence to the end.
_DEAD_STREAM_SECS = 1.0
_MAX_REVIVES = 2


class RingBuffer:
    """Fixed-size ring buffer for float32 audio samples."""

    def __init__(self, max_samples: int):
        self._buf = np.zeros(max_samples, dtype=np.float32)
        self._max = max_samples
        self._write_pos = 0
        self._filled = 0

    def append(self, data: np.ndarray) -> None:
        if self._max == 0:
            return
        flat = data.flatten()
        n = len(flat)
        if n >= self._max:
            # Data larger than buffer: just keep the tail
            self._buf[:] = flat[-self._max:]
            self._write_pos = 0
            self._filled = self._max
            return

        end = self._write_pos + n
        if end <= self._max:
            self._buf[self._write_pos:end] = flat
        else:
            first = self._max - self._write_pos
            self._buf[self._write_pos:] = flat[:first]
            self._buf[:n - first] = flat[first:]

        self._write_pos = end % self._max
        self._filled = min(self._filled + n, self._max)

    def get(self) -> np.ndarray:
        """Return buffered audio in chronological order."""
        if self._filled == 0:
            return np.zeros(0, dtype=np.float32)
        if self._filled < self._max:
            return self._buf[:self._filled].copy()
        # Full ring: read from write_pos (oldest) through the end
        return np.concatenate([
            self._buf[self._write_pos:],
            self._buf[:self._write_pos],
        ])

    def clear(self) -> None:
        self._write_pos = 0
        self._filled = 0


class AudioRecorder:
    """Audio recorder with a pre-buffer ring.

    While the stream is open, a ring buffer captures the last
    `prebuffer_secs` of audio. When recording starts, the ring buffer
    contents become the start of the recording, so no first syllable is lost.
    The idle policy (idle_audio.py) may park the stream between dictations;
    a recording started right after reopening has only what the ring caught
    since the open.
    """

    def __init__(
        self,
        cfg: AudioConfig,
        on_speech_pause: Callable[[], None] | None = None,
        vad: VadBackend | None = None,
    ):
        self.sample_rate = cfg.sample_rate
        self.device = None if cfg.device == "default" else cfg.device
        self.prebuffer_secs = cfg.prebuffer_secs

        self._ring = RingBuffer(int(self.prebuffer_secs * self.sample_rate))
        # Growable buffer: get_audio_so_far() is a view, not a re-concatenation
        # of every chunk (which made each interim pass O(recording length)).
        self._audio = AudioBuffer(cfg.sample_rate * 60)
        self._stream: sd.InputStream | None = None
        # Closed on purpose while idle (idle_audio.py): no stream is healthy
        # then, and the watchdog must not reopen it.
        self._parked = False
        # An open in progress (a Bluetooth profile switch can take seconds):
        # not a dead stream for the watchdog to reopen.
        self._opening = False
        self._lock = threading.Lock()
        self._recording = False
        self._tap: Callable[[np.ndarray], None] | None = None

        # VAD backend (Silero or RMS fallback)
        if vad is None:
            from voiceio.vad import RmsVad
            vad = RmsVad(threshold=cfg.silence_threshold)
        self._vad = vad

        # Streaming VAD
        self._on_speech_pause = on_speech_pause
        self._silence_duration = cfg.silence_duration
        self._silent_chunks = 0.0
        # High-water mark of _total_samples at the last speech-pause fire.
        # Session-local: reset in start() under the lock, only ever read/written
        # inside a single recording. Gates re-firing until enough new audio has
        # accumulated (see _callback).
        self._pause_fired_at = 0
        self._total_samples = 0
        # Where this recording's VAD heard speech (reset in start()).
        self._speech = SpeechSpans(cfg.sample_rate)

        # Auto-stop on sustained silence
        self._auto_stop_secs = cfg.auto_stop_silence_secs
        self._no_speech_secs = cfg.auto_stop_no_speech_secs
        self._sustained_silence = 0.0
        self._heard_speech = False
        # Raw-signal (amplitude) tracking for the muted-mic auto-stop, kept
        # separate from the VAD-based _heard_speech / _sustained_silence above.
        self._heard_signal = False
        self._recording_callbacks = 0
        self._stream_was_stalled = False
        self._silent_signal_secs = 0.0
        # Called with a reason: "silence" (spoke then paused) or "no_speech"
        # (nothing ever heard — a muted mic or a forgotten hotkey).
        self._on_auto_stop: Callable[[str], None] | None = None
        # Called (off the audio thread) when the stream dies mid-recording.
        self._on_dead_stream: Callable[[], None] | None = None
        self._revives = 0
        self._reviving = False

        # Heartbeat: updated by _callback, checked by health watchdog
        self._last_callback_time: float = 0.0
        self._opened_at: float = 0.0
        # Serializes stream open/close/reopen so watchdog and hotkey threads
        # never call PortAudio stop/close concurrently on the same stream.
        self._stream_lock = threading.RLock()
        self._reopen_gen: int = 0

        # Level meter for the current/last recording (peak, flat-top clipping)
        self._meter_peak = 0.0
        self._meter_clipped = 0
        self._meter_samples = 0

    def open_stream(self) -> None:
        """Start the always-on audio stream (feeds ring buffer)."""
        with self._stream_lock:
            self._parked = False
            if self._stream is not None:
                return
            # A heartbeat left over from before a close would read as a stale stream.
            self._last_callback_time = 0.0
            from voiceio import audio_devices
            with audio_devices.stream_in_use():
                self._opening = True
                try:
                    self._stream = audio_devices.open_bounded(self._start_stream, "mic")
                    self._opened_at = time.monotonic()
                except Exception:
                    # A stop stuck only briefly is a slow device: raise, and
                    # the watchdog retries.
                    if audio_devices.wedged():
                        audio_devices.restart_daemon(
                            "a mic stream stop never returned, and a new mic stream "
                            "cannot open")
                    raise
                finally:
                    self._opening = False
                log.info("Mic open: %s", self._describe_device(self._stream))
            log.debug("Audio stream opened (prebuffer=%.1fs)", self.prebuffer_secs)

    def _start_stream(self) -> sd.InputStream:
        # device=None is PortAudio's default input, a name is matched
        # against its device list: both resolved here, at every open.
        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=self._callback,
        )
        from voiceio import portaudio_mac
        portaudio_mac.detach(stream)
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        return stream

    def _describe_device(self, stream: object) -> str:
        """Which device an open stream captures from, for the log."""
        configured = "default" if self.device is None else repr(self.device)
        index = getattr(stream, "device", None)
        try:
            name = sd.query_devices(index)["name"]
        except Exception:
            name = "?"
        return f"{name!r} (index {index}, audio.device = {configured})"

    # Maximum seconds between callbacks before we consider the stream dead.
    # PortAudio typically fires every ~50-100ms; 5s covers long system sleeps.
    _HEARTBEAT_TIMEOUT = 5.0

    def stream_health(self) -> tuple[bool, str]:
        """Check audio stream health.  Returns (ok, reason).

        Failure modes detected:
        1. Stream object gone or closed     — device removed, close_stream() bug
        2. stream.active is False           — ALSA underrun, PulseAudio restart
        3. stream.stopped is True           — PortAudio callback abort/error
        4. Callback heartbeat stale         — stream "active" but no callbacks
           (device silently disconnected, PipeWire graph change, driver bug)
        """
        if self._parked or self._opening:
            return True, ""
        if self._stream is None:
            return False, "stream is None"
        if self._stream.closed:
            return False, "stream closed"
        if not self._stream.active:
            return False, "stream not active"
        if self._stream.stopped:
            return False, "stream stopped"
        ref_time = self._last_callback_time or self._opened_at
        if ref_time > 0:
            stale = time.monotonic() - ref_time
            if stale > self._HEARTBEAT_TIMEOUT:
                if self._last_callback_time > 0:
                    return False, f"no audio callback for {stale:.1f}s"
                return False, f"no audio callback since open ({stale:.1f}s)"
        return True, ""

    def is_zombie(self) -> bool:
        """Stream firing callbacks but delivering only digital zeros.

        The post-suspend PortAudio failure mode: the heartbeat stays healthy
        while the capture node is gone. Distinct from a merely-empty ring
        (fresh stream) or a muted mic (noise floor > 0 on real hardware).
        """
        if self._ring._filled < self._ring._max:
            return False  # ring not yet full — can't judge
        return not self.has_signal()

    @property
    def heard_signal(self) -> bool:
        """True if ANY real audio arrived during the recording just captured.

        Latches on the first non-silent chunk and is reset by start(), so after
        stop() it answers "did the mic actually deliver anything?" — False means
        a muted or dead mic for the whole take, whether it ended by hotkey or
        auto-stop.
        """
        return self._heard_signal

    @property
    def stream_was_stalled(self) -> bool:
        """True if the recording just finished received zero audio callbacks or
        stalled mid-recording (dead hardware/PipeWire stream, not a muted mic)."""
        return self._stream_was_stalled

    @property
    def has_received_callback(self) -> bool:
        """True once the currently open stream has delivered at least one callback."""
        return self._last_callback_time > 0.0

    def preflight_stalled(self, grace_secs: float = 0.5) -> bool:
        """True if an open stream has delivered zero callbacks for >= grace_secs.

        Catches a wedged device inside the 5s stream_health() grace window so
        recording start can warn immediately instead of letting the user speak
        into a dead stream.
        """
        if self._parked or self._stream is None:
            return False
        if self._last_callback_time > 0.0 or self._opened_at <= 0.0:
            return False
        return (time.monotonic() - self._opened_at) >= grace_secs

    def has_signal(self) -> bool:
        """Check if the pre-buffer ring contains non-silence audio.

        Returns False if the ring is all zeros (mic muted, wrong device,
        or stream not delivering real data).
        """
        buf = self._ring.get()
        if len(buf) == 0:
            return False
        # Check if peak amplitude is above a very low floor (~-80 dB).
        # Even "silence" from a working mic has some noise > 1e-4.
        return float(np.max(np.abs(buf))) > 1e-4

    def reopen_stream(self) -> None:
        """Close and reopen the audio stream (recovery from audio errors).
        PortAudio is re-initialised in between (rate-limited), so the reopen
        lands on the current default input, or the configured name's current
        index, rather than the device list from daemon start."""
        gen = self._reopen_gen
        with self._stream_lock:
            if self._parked:
                # The idle policy closed it after the caller saw it unhealthy.
                log.debug("Audio stream parked meanwhile, not reopening it")
                return
            if self._reopen_gen != gen and self._stream is not None:
                log.debug("Audio stream already reopened by another caller")
                return
            log.info("Reopening audio stream")
            self._reopen()

    def _reopen(self) -> None:
        with self._stream_lock:
            from voiceio import audio_devices
            if audio_devices.wedged():
                # The stream opened after the abandoned one is failing too, and
                # PortAudio cannot be re-initialised under the stuck call. A
                # stop stuck only briefly (a vanished device) does not count:
                # the refresh below skips the re-init and the open is fresh.
                audio_devices.restart_daemon(
                    "the mic stream needs a reopen while an earlier stop is stuck")
            audio_devices.refresh(close=self.close_stream)
            self._last_callback_time = 0.0
            self.open_stream()
            self._reopen_gen += 1

    def close_stream(self) -> None:
        """Stop the always-on audio stream. A stop that does not return in
        audio_devices.CLOSE_TIMEOUT_SECS is abandoned: this never holds the
        stream lock (or the caller's daemon lock) longer than that."""
        with self._stream_lock:
            stream, self._stream = self._stream, None
            if stream is None:
                return
            from voiceio import audio_devices
            try:
                audio_devices.stop_and_close(stream, "mic")
            finally:
                self._opened_at = 0.0
                self._ring.clear()

    def park(self) -> None:
        """Close the stream while idle; the next open_stream() resumes it.
        Never while recording: the caller holds the daemon's state lock."""
        with self._stream_lock:
            if self._recording:
                raise RuntimeError("cannot park the mic while recording")
            # Parked before the close: the watchdog reads this without the
            # lock, and a stream being closed is not a dead stream to reopen.
            self._parked = True
            self.close_stream()

    @property
    def is_parked(self) -> bool:
        return self._parked

    @property
    def is_open(self) -> bool:
        return self._stream is not None

    def start(self, tap: Callable[[np.ndarray], None] | None = None) -> None:
        """Start recording. Grabs ring buffer contents as the beginning.
        `tap` also gets every chunk of this recording (the crash spool)."""
        with self._lock:
            if self._recording:
                return
            # Ensure stream is running
            if self._stream is None:
                self.open_stream()
            # Reset VAD state between sessions
            self._vad.reset()
            # Grab pre-buffer
            prebuf = self._ring.get()
            self._audio.clear()
            if len(prebuf) > 0:
                self._audio.append(prebuf)
            self._tap = tap
            if tap is not None and len(prebuf) > 0:
                tap(prebuf)
            self._total_samples = len(self._audio)
            # The pre-buffer was never run through the VAD: counts as speech.
            self._speech = SpeechSpans(self.sample_rate, unchecked=len(self._audio))
            self._silent_chunks = 0.0
            self._sustained_silence = 0.0
            self._heard_speech = False
            self._heard_signal = False
            self._recording_callbacks = 0
            self._stream_was_stalled = False
            self._silent_signal_secs = 0.0
            self._revives = 0
            self._reviving = False
            self._pause_fired_at = 0
            self._meter_peak = 0.0
            self._meter_clipped = 0
            self._meter_samples = 0
            self._recording = True
            prebuf_ms = len(prebuf) / self.sample_rate * 1000
            log.info("Recording started (%.0fms pre-buffer)", prebuf_ms)

    def stop(self) -> np.ndarray | None:
        """Stop recording, return captured audio."""
        with self._lock:
            if not self._recording:
                return None
            self._recording = False
            self._tap = None
            heartbeat_stale = (
                self._last_callback_time > 0.0
                and (time.monotonic() - self._last_callback_time) > self._HEARTBEAT_TIMEOUT
            )
            self._stream_was_stalled = self._recording_callbacks == 0 or heartbeat_stale

            if not len(self._audio):
                log.warning("No audio captured")
                return None

            audio = self._audio.view().copy()
            self._audio.clear()
            duration = len(audio) / self.sample_rate
            if duration < 0.3:
                log.warning("Audio too short (%.1fs), skipping", duration)
                return None

            log.info("Recording stopped, %.1fs audio", duration)
            return audio

    def get_audio_so_far(self) -> np.ndarray | None:
        """Get all audio captured so far (for streaming)."""
        with self._lock:
            return self._audio.view() if len(self._audio) else None

    def mark_stop_press(self, pressed: bool = True) -> None:
        """The user pressed stop and the recording goes on for a tail: audio
        from here on is trimmed to its speech before decoding (SpeechSpans).
        False withdraws it (a press during the tail resumed recording)."""
        with self._lock:
            self._speech.press = len(self._audio) if pressed else None

    def speech_spans(self) -> SpeechSpans:
        """Where the VAD heard speech in the current (or just-stopped)
        recording; a snapshot, safe to keep after the next start()."""
        with self._lock:
            return self._speech.copy()

    def set_on_speech_pause(self, callback: Callable[[], None] | None) -> None:
        """Set/clear the speech pause callback (used by streaming session)."""
        with self._lock:
            self._on_speech_pause = callback

    def clear_on_speech_pause(self, callback: Callable[[], None]) -> None:
        """Clear the speech pause callback only if ``callback`` is still installed."""
        with self._lock:
            if self._on_speech_pause == callback:
                self._on_speech_pause = None

    def set_on_dead_stream(self, callback: Callable[[], None] | None) -> None:
        self._on_dead_stream = callback

    @property
    def silent_signal_secs(self) -> float:
        """Seconds of exact zeros since the last real audio (dead-mic check)."""
        return self._silent_signal_secs

    def revive_stream(self) -> None:
        """Reopen a stream that died mid-recording; the recording goes on in
        the new stream. Raises if the device can't be opened."""
        try:
            self._reopen()
        finally:
            self._silent_signal_secs = 0.0
            self._reviving = False

    def set_on_auto_stop(self, callback: Callable[[str], None] | None) -> None:
        """Set/clear the auto-stop callback (fires after sustained silence)."""
        self._on_auto_stop = callback

    def get_meter(self) -> dict[str, float]:
        """Level stats for the current or just-finished recording.

        clip_ratio counts only samples in flat-top runs (>=4 consecutive
        pinned samples) — true ADC saturation, not isolated plosive peaks.
        """
        n = max(self._meter_samples, 1)
        return {"peak": self._meter_peak, "clip_ratio": self._meter_clipped / n}

    @property
    def is_recording(self) -> bool:
        return self._recording

    def _callback(
        self, indata: np.ndarray, frames: int, time_info: object, status: object
    ) -> None:
        self._last_callback_time = time.monotonic()

        if status:
            log.warning("Audio stream status: %s", status)

        # Always feed ring buffer
        self._ring.append(indata)

        # Only collect chunks when recording
        if not self._recording:
            return

        self._recording_callbacks += 1
        chunk = indata.copy()
        with self._lock:
            self._audio.append(chunk)
            tap = self._tap
        if tap is not None:
            tap(chunk)
        chunk_start = self._total_samples
        self._total_samples += chunk.shape[0]

        # Level metering
        abs_chunk = np.abs(chunk.ravel())
        chunk_peak = float(abs_chunk.max(initial=0.0))
        self._meter_peak = max(self._meter_peak, chunk_peak)
        self._meter_samples += len(abs_chunk)

        # Raw-signal presence, independent of the VAD. A muted mic delivers
        # digital zeros; real audio (even speech the VAD fails to classify)
        # sits well above the floor. This — NOT the VAD — gates the muted-mic
        # auto-stop, so a recording is never cut while real audio is coming in.
        if chunk_peak > _SIGNAL_FLOOR:
            self._heard_signal = True
            self._silent_signal_secs = 0.0
        else:
            self._silent_signal_secs += frames / self.sample_rate
            if (self._heard_signal and self._silent_signal_secs >= _DEAD_STREAM_SECS
                    and self._on_dead_stream is not None and not self._reviving
                    and self._revives < _MAX_REVIVES):
                self._reviving = True
                self._revives += 1
                # Never from the audio thread: closing the stream waits on it.
                threading.Thread(target=self._on_dead_stream, daemon=True,
                                 name="revive-mic").start()
        pinned = abs_chunk >= 0.99
        if np.count_nonzero(pinned) >= 4:
            runs = np.convolve(pinned.astype(np.int8), np.ones(4, dtype=np.int8), "valid")
            if np.any(runs >= 4):
                self._meter_clipped += int(np.count_nonzero(pinned))

        # Silence detection via VAD backend
        chunk_secs = frames / self.sample_rate
        is_silent = not self._vad.is_speech(indata)
        with self._lock:
            self._speech.mark(chunk_start, self._total_samples, not is_silent)

        if is_silent:
            self._silent_chunks += chunk_secs
            self._sustained_silence += chunk_secs
        else:
            self._silent_chunks = 0.0
            self._sustained_silence = 0.0
            self._heard_speech = True

        # Streaming VAD: trigger transcription on speech pause, but only once
        # at least ~1s of new audio has accumulated since the last fire. The
        # high-water mark is session-local (reset in start()), so it can never
        # leak across recordings.
        if self._on_speech_pause is not None:
            has_new = self._total_samples > self._pause_fired_at + self.sample_rate
            if self._silent_chunks >= self._silence_duration and has_new:
                self._silent_chunks = 0.0
                self._pause_fired_at = self._total_samples
                self._on_speech_pause()

        # Auto-stop after sustained silence (only after hearing speech)
        if (self._on_auto_stop is not None
                and self._auto_stop_secs > 0
                and self._heard_speech
                and self._sustained_silence >= self._auto_stop_secs):
            # Capture and clear callback before firing to prevent
            # the next audio chunk from re-triggering (single-fire)
            cb = self._on_auto_stop
            self._on_auto_stop = None
            self._sustained_silence = 0.0
            log.info("Auto-stopping after %.0fs of silence", self._auto_stop_secs)
            cb("silence")

        # Safety net for a dead mic: NO raw audio signal at all for a long
        # time — the mic is muted / unplugged / delivering zeros, never merely
        # that the VAD didn't flag speech (that would cut real dictation off
        # mid-sentence). _heard_signal latches on the first non-zero chunk, so
        # this only fires for a mic that was silent from the very start.
        elif (self._on_auto_stop is not None
                and self._no_speech_secs > 0
                and not self._heard_signal
                and self._silent_signal_secs >= self._no_speech_secs):
            cb = self._on_auto_stop
            self._on_auto_stop = None
            self._silent_signal_secs = 0.0
            log.info("Auto-stopping: no mic signal in %.0fs (muted?)",
                     self._no_speech_secs)
            cb("no_speech")
