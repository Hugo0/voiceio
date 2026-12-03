"""A PortAudio call that never returns must not freeze the daemon.

12-02: the mic's idle close (keep_warm = never) hung in Pa_StopStream inside
CoreAudio for 12 hours. It held the recorder's stream lock and the daemon's
state lock. The watchdog read the stream being closed as dead and queued
behind the close to reopen it, and every hotkey press queued behind the state
lock. These fake streams block in stop() (or start()) the way CoreAudio did.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from voiceio import audio_devices, feedback
from voiceio.config import AudioConfig, Config
from voiceio.idle_audio import IdleAudio
from voiceio.recorder import AudioRecorder
from voiceio.watchdog import Watchdog

BOUND = 0.2   # CLOSE_TIMEOUT_SECS and OPEN_TIMEOUT_SECS here


class Aborted(Exception):
    """os.abort() in these tests; the real one ends the process."""


class FakeStream:
    """A sounddevice stream. stop() blocks while `hang` is set and not
    released; start() blocks on the class's `hang_start`."""
    made: list[FakeStream] = []
    hang_start: threading.Event | None = None
    fail_open = False

    def __init__(self, **kwargs):
        if FakeStream.fail_open:
            raise RuntimeError("PortAudio: internal error")
        self.hang: threading.Event | None = None
        self.stopping = threading.Event()
        self.active, self.stopped, self.closed = False, True, False
        self.latency, self.samplerate = 0.08, 44100
        FakeStream.made.append(self)

    def start(self):
        if FakeStream.hang_start is not None:
            FakeStream.hang_start.wait()
        self.active, self.stopped = True, False

    def stop(self):
        self.stopping.set()
        if self.hang is not None:
            self.hang.wait()
        self.active, self.stopped = False, True

    def close(self):
        self.closed = True

    def write(self, data):
        pass


@pytest.fixture(autouse=True)
def coreaudio(monkeypatch):
    """Fake streams, short bounds, and an os.abort() that raises Aborted."""
    FakeStream.made, FakeStream.hang_start, FakeStream.fail_open = [], None, False
    fake = SimpleNamespace(InputStream=FakeStream, OutputStream=FakeStream)
    monkeypatch.setattr("voiceio.recorder.sd", fake)
    monkeypatch.setattr(feedback, "sd", fake)
    monkeypatch.setattr(feedback, "_stream", None)
    monkeypatch.setattr(audio_devices, "CLOSE_TIMEOUT_SECS", BOUND)
    monkeypatch.setattr(audio_devices, "OPEN_TIMEOUT_SECS", BOUND)
    monkeypatch.setattr(audio_devices, "_stuck", 0)

    def abort():
        raise Aborted
    monkeypatch.setattr(os, "abort", abort)
    yield
    # Let every stuck helper thread return, and its count with it.
    if FakeStream.hang_start is not None:
        FakeStream.hang_start.set()
    for stream in FakeStream.made:
        if stream.hang is not None:
            stream.hang.set()
    deadline = time.monotonic() + 2
    while audio_devices._stuck > 0 and time.monotonic() < deadline:
        time.sleep(0.01)


def _hang(stream: FakeStream) -> FakeStream:
    stream.hang = threading.Event()
    return stream


def _watchdog(rec: AudioRecorder) -> Watchdog:
    cfg = Config()
    cfg.tray.enabled = False
    return Watchdog(cfg, decoder=MagicMock(), recorder=rec, typers=MagicMock(),
                    ibus=MagicMock(), session=lambda: None, is_idle=lambda: True,
                    is_recording=lambda: False, on_decoder_failed=MagicMock(),
                    on_hotkey=MagicMock(), shutdown=threading.Event())


# ── A stuck close holds no lock past its bound ──────────────────────────

def test_an_idle_close_stuck_in_stop_frees_the_state_lock_and_the_stream_lock():
    state_lock = threading.Lock()
    now = [1000.0]
    rec = AudioRecorder(AudioConfig())
    pol = IdleAudio("never", 5, recorder=rec, cues=lambda: True, lock=state_lock,
                    can_close=lambda: True, clock=lambda: now[0])
    pol.ensure_open()                                # the dictation's mic + cue
    mic = _hang(rec._stream)
    now[0] += 60                                     # the never-mode grace ran out

    closer = threading.Thread(target=pol.tick)
    closer.start()
    assert mic.stopping.wait(1)
    closer.join(BOUND * 10)
    assert not closer.is_alive()                     # gave up on the stop
    assert state_lock.acquire(timeout=1)             # a hotkey gets the state lock
    state_lock.release()
    assert rec._stream_lock.acquire(timeout=1)       # and the mic's stream lock
    rec._stream_lock.release()
    assert rec.is_parked and not rec.is_open and not feedback.cue_stream_open()
    assert audio_devices.stuck()
    assert rec.stream_health() == (True, "")


def test_a_hotkey_during_a_stuck_idle_close_records_on_a_fresh_mic():
    from test_idle_audio import _make_app

    from voiceio.app import _State
    vio = _make_app("never")
    vio._idle_audio.ensure_open()
    mic = _hang(vio.recorder._stream)
    vio._idle_audio._last_activity = None            # the grace ran out

    closer = threading.Thread(target=vio._idle_audio.tick)
    closer.start()
    assert mic.stopping.wait(1)                      # the close holds the state lock
    t0 = time.monotonic()
    vio.on_hotkey()
    assert time.monotonic() - t0 < BOUND + 1
    assert vio._state == _State.RECORDING and vio.recorder.is_recording
    assert vio.recorder.is_open and vio.recorder._stream is not mic
    closer.join(1)
    assert not closer.is_alive()


def test_a_stuck_cue_stop_is_abandoned_too():
    assert feedback.open_cue_stream()
    cue = _hang(feedback._stream)
    t0 = time.monotonic()
    assert feedback.close_cue_stream()
    assert time.monotonic() - t0 < BOUND + 1
    assert cue.stopping.is_set() and not feedback.cue_stream_open()
    assert audio_devices.stuck()


def test_a_stop_that_returns_late_clears_the_stuck_state(caplog):
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    mic = _hang(rec._stream)
    with caplog.at_level(logging.ERROR, logger="voiceio.audio_devices"):
        rec.park()
    assert audio_devices.stuck() and "stream abandoned" in caplog.text
    mic.hang.set()
    deadline = time.monotonic() + 2
    while audio_devices.stuck():
        assert time.monotonic() < deadline, "the late return was not counted"
        time.sleep(0.01)
    assert mic.closed


# ── The watchdog and a mic being parked ─────────────────────────────────

def test_the_watchdog_leaves_a_mic_being_parked_alone(monkeypatch, caplog):
    monkeypatch.setattr(audio_devices, "CLOSE_TIMEOUT_SECS", 5.0)
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    mic = _hang(rec._stream)
    rec._last_callback_time = time.monotonic() - 9.7   # callbacks ended with the stop
    parker = threading.Thread(target=rec.park)
    parker.start()
    assert mic.stopping.wait(1)

    t0 = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="voiceio"):
        _watchdog(rec).check()
    assert time.monotonic() - t0 < 1                 # did not queue behind the close
    assert "unhealthy" not in caplog.text
    mic.hang.set()
    parker.join(2)
    assert rec.is_parked and not rec.is_open and len(FakeStream.made) == 1


def test_the_watchdog_leaves_a_mic_being_opened_alone(monkeypatch, caplog):
    """12-03: the hotkey's open waited on CoreAudio; the watchdog read the
    stream as None and queued a reopen behind it."""
    monkeypatch.setattr(audio_devices, "OPEN_TIMEOUT_SECS", 5.0)
    FakeStream.hang_start = threading.Event()
    rec = AudioRecorder(AudioConfig())
    opener = threading.Thread(target=rec.open_stream)
    opener.start()
    while not FakeStream.made:
        time.sleep(0.01)

    t0 = time.monotonic()
    with caplog.at_level(logging.WARNING, logger="voiceio"):
        _watchdog(rec).check()
    assert time.monotonic() - t0 < 1                 # did not queue behind the open
    assert "unhealthy" not in caplog.text
    FakeStream.hang_start.set()
    opener.join(2)
    assert rec.is_open and len(FakeStream.made) == 1


def test_a_reopen_queued_behind_the_idle_close_does_not_unpark_the_mic(monkeypatch):
    """The 12-02 order: the watchdog judged the stream dead, then waited for
    the lock while the park ran. Once the park is done there is nothing to
    reopen."""
    monkeypatch.setattr(audio_devices, "CLOSE_TIMEOUT_SECS", 5.0)
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    mic = _hang(rec._stream)
    parker = threading.Thread(target=rec.park)
    parker.start()
    assert mic.stopping.wait(1)
    reopener = threading.Thread(target=rec.reopen_stream)
    reopener.start()
    reopener.join(0.1)
    assert reopener.is_alive()                       # waits for the stream lock
    mic.hang.set()
    parker.join(2)
    reopener.join(2)
    assert rec.is_parked and not rec.is_open and len(FakeStream.made) == 1


# ── Self-heal: a fresh stream, else a restart by the service manager ────

def test_no_portaudio_reinit_under_a_stuck_stop(monkeypatch):
    reinits = []
    monkeypatch.setattr(audio_devices, "_reinitialize", lambda: reinits.append(1))
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    old = _hang(rec._stream)
    rec.reopen_stream()                              # dead stream: close is abandoned
    assert audio_devices.stuck() and reinits == []   # Pa_Terminate would free `old`
    assert rec.is_open and rec._stream is not old    # a fresh stream, same PortAudio
    assert audio_devices.refresh() is False and reinits == []


def test_a_mic_that_cannot_open_after_a_stuck_stop_restarts_the_daemon(caplog):
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    FakeStream.fail_open = True
    with caplog.at_level(logging.CRITICAL), pytest.raises(Aborted):
        rec.open_stream()                            # the next hotkey
    assert "Audio stack stuck" in caplog.text


def test_an_open_failure_without_a_stuck_stop_is_an_ordinary_error():
    rec = AudioRecorder(AudioConfig())
    FakeStream.fail_open = True
    with pytest.raises(RuntimeError, match="internal error"):
        rec.open_stream()


def test_an_open_that_never_returns_restarts_the_daemon():
    FakeStream.hang_start = threading.Event()
    rec = AudioRecorder(AudioConfig())
    with pytest.raises(Aborted):
        rec.open_stream()


def test_a_reopen_while_a_stop_is_stuck_restarts_the_daemon():
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    rec.open_stream()                                # fresh stream after the stuck one
    fresh = rec._stream
    with pytest.raises(Aborted):
        rec.reopen_stream()                          # it is failing as well
    assert not fresh.stopping.is_set()               # no second stop into the wedge


def test_a_second_stuck_stop_restarts_the_daemon():
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    rec.open_stream()
    _hang(rec._stream)
    with pytest.raises(Aborted):
        rec.park()
