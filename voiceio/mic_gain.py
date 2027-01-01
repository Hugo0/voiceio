"""Mic input gain that follows your recordings ([audio] auto_gain).

Clipping can't be repaired after the ADC, so the fix is the input volume.
After each recording:

  clipped (flat-top runs in >= 0.5% of samples)
      → lower the default source's volume by a fifth, and remember that the
        old level clipped: it is never raised back to it
  three spoken recordings in a row that peaked below 0.1
      → raise it by a fifth, staying under the level that clipped

Only the default PipeWire/Pulse source is touched (wpctl, else pactl), and
never below 10% or above 100%. What was learned belongs to the microphone it
was learned on: another one that becomes the default starts fresh. A device
chosen in [audio] device is the user's to set.
"""
from __future__ import annotations

import logging
import re
import wave
from dataclasses import dataclass
from pathlib import Path

from voiceio import quiet_audio
from voiceio.quiet_audio import _Caller

log = logging.getLogger(__name__)

CLIP_RATIO = 0.005
QUIET_PEAK = 0.1
QUIET_STREAK = 3
MIN_SPEECH_SECS = 3.0
STEP = 0.8
FLOOR, CEILING = 0.10, 1.0

PIPEWIRE_BLOCK_AGC_HINT = (
    "stop browsers/Discord from raising mic gain: put "
    "pulse.rules = [{ matches = ["
    "{ application.process.binary = \"chrome\" } "
    "{ application.process.binary = \"chromium\" } "
    "{ application.process.binary = \"brave\" } "
    "{ application.process.binary = \"Discord\" } "
    "{ application.process.binary = \"electron\" }"
    "] actions = { quirks = [ block-source-volume ] } }] "
    "in ~/.config/pipewire/pipewire-pulse.conf.d/block-agc.conf "
    "and run: systemctl --user restart pipewire-pulse"
)


class _WpctlSource:
    def __init__(self, call: _Caller):
        self._call = call

    def default(self) -> tuple[str, str | None]:
        """(what to address it by, its name) of the default microphone now.
        The name is None when the tool doesn't tell."""
        out = self._call("wpctl", "inspect", "@DEFAULT_AUDIO_SOURCE@") or ""
        number = re.match(r"id (\d+),", out)
        name = re.search(r'\bnode\.name = "([^"]+)"', out)
        return (number[1] if number else "@DEFAULT_AUDIO_SOURCE@", name[1] if name else None)

    def get(self, source: str) -> float | None:
        m = re.match(r"Volume: ([\d.]+)", self._call("wpctl", "get-volume", source) or "")
        return float(m[1]) if m else None

    def set(self, source: str, volume: float) -> bool:
        return self._call("wpctl", "set-volume", source, f"{volume:.2f}") is not None


class _PactlSource:
    def __init__(self, call: _Caller):
        self._call = call

    def default(self) -> tuple[str, str | None]:
        name = (self._call("pactl", "get-default-source") or "").strip() or None
        return name or "@DEFAULT_SOURCE@", name

    def get(self, source: str) -> float | None:
        m = re.search(r"(\d+)%", self._call("pactl", "get-source-volume", source) or "")
        return int(m[1]) / 100 if m else None

    def set(self, source: str, volume: float) -> bool:
        return self._call("pactl", "set-source-volume", source,
                          f"{round(volume * 100)}%") is not None


@dataclass
class Change:
    old: float
    new: float
    reason: str   # "clipping" | "quiet" | "restored"


@dataclass
class _Learned:
    """What the recordings taught about one microphone."""
    clipped_at: float | None = None   # lowest level known to clip
    last_good: float | None = None    # last non-clipping target level
    quiet: int = 0                    # very quiet recordings in a row


def _default_source(run=None):
    call = _Caller(run)
    # Through the module: tests swap quiet_audio._which/_run for guards.
    if quiet_audio._which("wpctl"):
        return _WpctlSource(call)
    if quiet_audio._which("pactl"):
        return _PactlSource(call)
    return None


def current_volume(run=None) -> float | None:
    """Read-only query of the default input source volume (0.0-1.5+), or None."""
    src = _default_source(run)
    if src is None:
        return None
    try:
        return src.get(src.default()[0])
    except Exception:  # noqa: BLE001
        return None


def measure_wav_level(path: Path) -> tuple[float, float] | None:
    """Return (peak, clip_ratio) for a 16-bit PCM WAV using recorder.py's
    flat-top run rule (>=4 consecutive pinned samples >= 0.99)."""
    import numpy as np
    try:
        with wave.open(str(path), "rb") as wf:
            pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    except (OSError, wave.Error):
        return None
    if len(pcm) == 0:
        return (0.0, 0.0)
    abs_s = np.abs(pcm.astype(np.float32) / 32768.0)
    peak = float(abs_s.max())
    pinned = abs_s >= 0.99
    clipped = 0
    if int(np.count_nonzero(pinned)) >= 4:
        runs = np.convolve(pinned.astype(np.int8), np.ones(4, dtype=np.int8), "valid")
        if np.any(runs >= 4):
            clipped = int(np.count_nonzero(pinned))
    return (peak, clipped / len(abs_s))


def latest_recording_level(recordings_dir: Path | None = None) -> tuple[float, float] | None:
    """(peak, clip_ratio) of the newest retained recording, if any."""
    from voiceio import config
    d = recordings_dir if recordings_dir is not None else config.RECORDINGS_DIR
    if not d.is_dir():
        return None
    wavs = list(d.glob("*.wav"))
    if not wavs:
        return None
    try:
        newest = max(wavs, key=lambda p: p.stat().st_mtime)
    except OSError:
        return None
    return measure_wav_level(newest)


class MicGain:
    def __init__(self, enabled: bool = True, device: str = "default", run=None):
        self._source = _default_source(run) if (enabled and device in ("", "default")) else None
        self._learned: dict[str, _Learned] = {}   # by the microphone's name
        self._began_on: str | None = None         # the one this recording started on

    @property
    def active(self) -> bool:
        return self._source is not None

    def _about(self, name: str | None) -> _Learned:
        # A microphone without a name could be any: nothing is kept for it.
        return self._learned.setdefault(name, _Learned()) if name else _Learned()

    def before_recording(self) -> Change | None:
        """At recording start: if another app (e.g. browser WebRTC AGC) pushed
        this microphone back to or above the level it clipped at, put it back to
        its last good level. Never raises."""
        if self._source is None:
            return None
        try:
            source, self._began_on = self._source.default()
            learned = self._about(self._began_on)
            if learned.clipped_at is None or learned.last_good is None:
                return None
            cur = self._source.get(source)
            if cur is None or cur < learned.clipped_at:
                return None
            return self._set(source, cur, learned.last_good, "restored")
        except Exception:  # noqa: BLE001
            log.debug("mic gain pre-recording check failed", exc_info=True)
            return None

    def after_recording(self, peak: float, clip_ratio: float, secs: float) -> Change | None:
        """Adjust after one recording; the change made, if any. Never raises."""
        if self._source is None:
            return None
        try:
            source, name = self._source.default()
            if self._began_on and name != self._began_on:
                return None   # switched while recording: whose level was it?
            return self._adjust(source, self._about(name), peak, clip_ratio, secs)
        except Exception:  # noqa: BLE001 — a gain tweak must never break dictation
            log.debug("mic gain adjustment failed", exc_info=True)
            return None

    def _adjust(self, source: str, learned: _Learned,
                peak: float, clip_ratio: float, secs: float) -> Change | None:
        if clip_ratio >= CLIP_RATIO:
            learned.quiet = 0
            old = self._source.get(source)
            if old is None:
                return None
            learned.clipped_at = old if learned.clipped_at is None else min(learned.clipped_at, old)
            new = max(FLOOR, round(old * STEP, 2))
            learned.last_good = new
            return self._set(source, old, new, "clipping")
        if secs < MIN_SPEECH_SECS or peak <= 0:
            return None   # too short to judge, or a dead/muted mic: not a gain problem
        if peak >= QUIET_PEAK:
            learned.quiet = 0
            return None
        learned.quiet += 1
        if learned.quiet < QUIET_STREAK:
            return None
        learned.quiet = 0
        old = self._source.get(source)
        if old is None:
            return None
        top = CEILING if learned.clipped_at is None else min(CEILING, round(learned.clipped_at * STEP, 2))
        new = min(top, round(old / STEP, 2))
        change = self._set(source, old, new, "quiet")
        if change is not None:
            learned.last_good = new
        return change

    def _set(self, source: str, old: float, new: float, reason: str) -> Change | None:
        if abs(new - old) < 0.005 or not self._source.set(source, new):
            return None
        log.info("Mic gain %s: input volume %.0f%% → %.0f%%", reason, old * 100, new * 100)
        return Change(old, new, reason)
