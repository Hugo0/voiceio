"""TTS audio playback with cancellation support."""
from __future__ import annotations

import logging
import threading
import time

import numpy as np

from voiceio import audio_devices

log = logging.getLogger(__name__)

_CHUNK_SIZE = 4096


def _open(sample_rate: int):
    from voiceio.feedback import open_output_stream
    stream = open_output_stream(samplerate=sample_rate)
    if stream is not None:
        stream.start()
    return stream


class TTSPlayer:
    """Plays TTS audio with responsive cancellation."""

    def __init__(self):
        self._cancel = threading.Event()
        self._playing = threading.Event()

    def play(self, audio: np.ndarray, sample_rate: int,
             stop: threading.Event | None = None) -> None:
        """Play audio synchronously. Check cancel between chunks, and `stop`:
        the caller's own, which counts even if it was set just before this
        call, where a cancel() is of what played before."""
        if audio.size == 0:
            return

        self._cancel.clear()
        self._playing.set()

        # Ensure mono int16
        if audio.ndim > 1:
            audio = audio[:, 0]
        audio = audio.astype(np.int16).reshape(-1, 1)

        try:
            # Open to close: a PortAudio re-init meanwhile would free the stream.
            with audio_devices.stream_in_use():
                stream = audio_devices.open_bounded(lambda: _open(sample_rate), "speech")
                if stream is None:
                    log.warning("TTS: no audio output device")
                    return
                self._write(stream, audio, stop)
        except Exception:
            log.debug("TTS playback error", exc_info=True)
        finally:
            self._playing.clear()

    def _write(self, stream, audio: np.ndarray, stop: threading.Event | None) -> None:
        """Play it all and close the stream. On a thread of its own: when the
        output device vanishes, a write may never return. The stream is then
        left to that thread, which closes it if the write does return, and the
        caller goes on."""
        done = threading.Event()
        errors: list[Exception] = []
        lock = threading.Lock()
        began = time.monotonic()    # the write in progress; None: given up on it

        def run() -> None:
            nonlocal began
            for offset in range(0, len(audio), _CHUNK_SIZE):
                if errors or self._cancel.is_set() or stop is not None and stop.is_set():
                    break
                with audio_devices.in_flight("speech write"):
                    try:
                        stream.write(audio[offset:offset + _CHUNK_SIZE])
                    except Exception as e:  # noqa: BLE001 — raised below
                        errors.append(e)
                    with lock:
                        late = began is None
                        began = None if late else time.monotonic()
                    if late:    # still in flight, so that no re-init frees it before
                        audio_devices.stop_and_close(stream, "speech")
                        return
            done.set()

        threading.Thread(target=run, daemon=True, name="speech-write").start()
        limit = audio_devices.CLOSE_TIMEOUT_SECS
        while not done.wait(limit / 4):
            with lock:
                if time.monotonic() - began > limit:
                    began = None
                    log.warning("The sound output does not answer; stopped reading aloud")
                    return
        audio_devices.stop_and_close(stream, "speech")
        if errors:
            raise errors[0]

    def cancel(self) -> None:
        """Cancel any ongoing playback."""
        self._cancel.set()

    def is_playing(self) -> bool:
        return self._playing.is_set()
