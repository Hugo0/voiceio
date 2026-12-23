"""TTS engine protocol and shared types."""
from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Protocol

import numpy as np

from voiceio.backends import ProbeResult


class SynthesisStopped(Exception):
    """`stop` was set: nobody wants the audio any more."""


def check(stop: threading.Event | None) -> None:
    """Raise if the caller has asked for the work to stop."""
    if stop is not None and stop.is_set():
        raise SynthesisStopped


OnAudio = Callable[[np.ndarray, int], None]     # int16 mono samples, sample rate


class TTSEngine(Protocol):
    """Interface that all TTS engines implement.

    An engine that makes its audio in pieces says so with `streams = True`:
    its `synthesize` then also takes `on_audio: OnAudio`, hands it each piece
    as soon as it is made, and returns only what it did not hand over."""

    name: str

    def probe(self) -> ProbeResult:
        """Check if this engine can work on the current system."""
        ...

    def synthesize(self, text: str, voice: str, speed: float,
                   stop: threading.Event | None = None) -> tuple[np.ndarray, int]:
        """Convert text to audio.

        Returns (audio, sample_rate) where audio is mono int16 numpy array.
        Raises SynthesisStopped soon after `stop` is set: at the next piece of
        audio the engine makes, or at the end for one that makes only one.
        """
        ...

    def shutdown(self) -> None:
        """Release resources."""
        ...
