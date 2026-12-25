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

import numpy as np
import pytest

from test_concurrency_lockdown import stopping_app  # noqa: F401 — a fixture

from voiceio import audio_devices, feedback
from voiceio.config import AudioConfig, Config
from voiceio.idle_audio import IdleAudio
from voiceio.recorder import AudioRecorder
from voiceio.watchdog import Watchdog

BOUND = 0.2   # CLOSE_TIMEOUT_SECS and OPEN_TIMEOUT_SECS here


class Restarted(Exception):
    """os._exit() or os.abort() in these tests; the real ones end the process."""

    def __init__(self, how):
        super().__init__(how)
        self.how = how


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
    """Fake streams, short bounds, os._exit() and os.abort() that raise
    Restarted, and audio_devices' clock: the returned [now], which only the
    test moves."""
    FakeStream.made, FakeStream.hang_start, FakeStream.fail_open = [], None, False
    fake = SimpleNamespace(InputStream=FakeStream, OutputStream=FakeStream)
    monkeypatch.setattr("voiceio.recorder.sd", fake)
    monkeypatch.setattr(feedback, "sd", fake)
    monkeypatch.setattr(feedback, "_stream", None)
    monkeypatch.setattr(audio_devices, "CLOSE_TIMEOUT_SECS", BOUND)
    monkeypatch.setattr(audio_devices, "OPEN_TIMEOUT_SECS", BOUND)
    monkeypatch.setattr(audio_devices, "_stuck", [])
    now = [1000.0]
    monkeypatch.setattr(audio_devices, "_clock", lambda: now[0])
    monkeypatch.setattr(audio_devices, "sys", SimpleNamespace(platform="linux"))

    def abort():
        raise Restarted("abort")

    def exit_(code):
        raise Restarted(code)
    monkeypatch.setattr(os, "abort", abort)
    monkeypatch.setattr(os, "_exit", exit_)
    yield now
    # Let every stuck helper thread return, and its count with it.
    if FakeStream.hang_start is not None:
        FakeStream.hang_start.set()
    for stream in FakeStream.made:
        if stream.hang is not None:
            stream.hang.set()
    deadline = time.monotonic() + 2
    while audio_devices._stuck and time.monotonic() < deadline:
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
    assert time.monotonic() - t0 < BOUND + 4      # a stuck stop never returns
    assert vio._state == _State.RECORDING and vio.recorder.is_recording
    assert vio.recorder.is_open and vio.recorder._stream is not mic
    closer.join(1)
    assert not closer.is_alive()


def test_a_stuck_cue_stop_is_abandoned_too():
    assert feedback.open_cue_stream()
    cue = _hang(feedback._stream)
    t0 = time.monotonic()
    assert feedback.close_cue_stream()
    assert time.monotonic() - t0 < BOUND + 4      # a stuck stop never returns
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
    assert time.monotonic() - t0 < 3     # did not queue behind the close, which takes 5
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
    assert time.monotonic() - t0 < 3     # did not queue behind the open, which takes 5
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


def test_a_mic_that_cannot_open_after_a_stuck_stop_restarts_the_daemon(coreaudio, caplog):
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    coreaudio[0] += audio_devices.WEDGED_AFTER_SECS   # the stop is wedged by now
    FakeStream.fail_open = True
    with caplog.at_level(logging.CRITICAL), pytest.raises(Restarted):
        rec.open_stream()                            # the next hotkey
    assert "audio stack wedged, restarting:" in caplog.text


def test_an_open_failure_after_a_stop_stuck_briefly_is_an_ordinary_error(coreaudio):
    """A vanished USB or Bluetooth device can make a stop slow, not wedged:
    the watchdog retries the open with backoff."""
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    coreaudio[0] += audio_devices.WEDGED_AFTER_SECS - 1
    FakeStream.fail_open = True
    with pytest.raises(RuntimeError, match="internal error"):
        rec.open_stream()
    assert audio_devices.stuck() and not audio_devices.wedged()


def test_an_open_failure_without_a_stuck_stop_is_an_ordinary_error():
    rec = AudioRecorder(AudioConfig())
    FakeStream.fail_open = True
    with pytest.raises(RuntimeError, match="internal error"):
        rec.open_stream()


def test_an_open_that_never_returns_restarts_the_daemon():
    FakeStream.hang_start = threading.Event()
    rec = AudioRecorder(AudioConfig())
    with pytest.raises(Restarted):
        rec.open_stream()


def test_a_reopen_while_a_stop_is_wedged_restarts_the_daemon(coreaudio):
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    rec.open_stream()                                # fresh stream after the stuck one
    fresh = rec._stream
    coreaudio[0] += audio_devices.WEDGED_AFTER_SECS
    with pytest.raises(Restarted):
        rec.reopen_stream()                          # it is failing as well
    assert not fresh.stopping.is_set()               # no second stop into the wedge


def test_a_reopen_after_a_slow_stop_opens_a_fresh_stream(coreaudio):
    """A stop just past CLOSE_TIMEOUT_SECS (a vanished device on PipeWire)
    is not a wedge: the reopen goes ahead."""
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    rec.open_stream()
    fresh = rec._stream
    coreaudio[0] += audio_devices.WEDGED_AFTER_SECS - 1
    rec.reopen_stream()
    assert fresh.stopping.is_set() and fresh.closed  # closed as a reopen does
    assert rec.is_open and rec._stream not in (fresh, FakeStream.made[0])
    assert len(FakeStream.made) == 3


def test_a_second_stuck_stop_while_one_is_wedged_restarts_the_daemon(coreaudio):
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    coreaudio[0] += audio_devices.WEDGED_AFTER_SECS
    rec.open_stream()
    _hang(rec._stream)
    with pytest.raises(Restarted):
        rec.park()


def test_a_second_slow_stop_is_abandoned_too(coreaudio):
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    coreaudio[0] += 5
    rec.open_stream()
    _hang(rec._stream)
    rec.park()                                       # no restart
    assert len(audio_devices._stuck) == 2 and not audio_devices.wedged()
    coreaudio[0] += audio_devices.WEDGED_AFTER_SECS - 5
    assert audio_devices.wedged()                    # the first one's age counts


def test_wedged_follows_the_oldest_stop_still_stuck(coreaudio):
    rec = AudioRecorder(AudioConfig())
    rec.open_stream()
    first = _hang(rec._stream)
    rec.park()
    coreaudio[0] += 20
    rec.open_stream()
    _hang(rec._stream)
    rec.park()
    first.hang.set()                                 # the old one returns after all
    deadline = time.monotonic() + 2
    while len(audio_devices._stuck) > 1:
        assert time.monotonic() < deadline
        time.sleep(0.01)
    coreaudio[0] += audio_devices.WEDGED_AFTER_SECS - 1
    assert not audio_devices.wedged()                # the second is 29 s old
    coreaudio[0] += 1
    assert audio_devices.wedged()


# ── How restart_daemon ends the process ─────────────────────────────────

def test_on_linux_the_restart_is_a_nonzero_exit_not_an_abort():
    """systemd's Restart=on-failure restarts it, with no core dump per cycle."""
    with pytest.raises(Restarted) as e:
        audio_devices.restart_daemon("test")
    assert e.value.how == audio_devices.RESTART_EXIT_CODE != 0


def test_on_macos_the_restart_is_an_abort(monkeypatch):
    """launchd's KeepAlive {Crashed: true} restarts only after a signal."""
    monkeypatch.setattr(audio_devices, "sys", SimpleNamespace(platform="darwin"))
    with pytest.raises(Restarted) as e:
        audio_devices.restart_daemon("test")
    assert e.value.how == "abort"


def test_the_cleanup_runs_before_the_restart():
    order = []
    audio_devices.set_before_restart(lambda: order.append("cleanup"))
    with pytest.raises(Restarted):
        try:
            audio_devices.restart_daemon("test")
        finally:
            order.append("exit")
    assert order == ["cleanup", "exit"]


def test_a_failing_cleanup_does_not_stop_the_restart(caplog):
    def fail():
        raise OSError("gsettings is gone")
    audio_devices.set_before_restart(fail)
    with caplog.at_level(logging.ERROR), pytest.raises(Restarted):
        audio_devices.restart_daemon("test")
    assert "cleanup before restart failed:" in caplog.text


def test_a_hung_cleanup_does_not_stop_the_restart(monkeypatch):
    monkeypatch.setattr(audio_devices, "BEFORE_RESTART_TIMEOUT_SECS", BOUND)
    never = threading.Event()
    audio_devices.set_before_restart(never.wait)
    t0 = time.monotonic()
    with pytest.raises(Restarted):
        audio_devices.restart_daemon("test")
    assert time.monotonic() - t0 < BOUND + 4      # a stuck stop never returns
    never.set()


# ── The daemon's cleanup before a restart, and during its shutdown ──────

def test_the_daemon_registers_its_cleanup(stopping_app, tmp_path):  # noqa: F811
    from voiceio import config
    vio = stopping_app
    vio.run()
    assert audio_devices._before_restart == vio._before_restart
    # Run after the shutdown released it: a new daemon's PID file stays.
    (tmp_path / "pid").write_text("4242")
    vio._ibus.shutdown.reset_mock()
    audio_devices._before_restart()
    assert (tmp_path / "pid").read_text() == "4242"
    vio._ibus.shutdown.assert_called_once()          # a no-op once restored
    assert config.PID_PATH == tmp_path / "pid"


def test_the_cleanup_releases_the_pid_file_and_restores_ibus(stopping_app, tmp_path):  # noqa: F811
    vio = stopping_app
    vio._pid_fd = open(tmp_path / "pid", "a")
    vio._before_restart()
    assert not (tmp_path / "pid").exists() and vio._pid_fd.closed
    vio._ibus.shutdown.assert_called_once()


def test_a_wedged_stop_during_shutdown_still_restores_ibus_and_the_pid_file(
        stopping_app, coreaudio, monkeypatch, tmp_path, caplog):  # noqa: F811
    """A second stuck stop inside the shutdown must not end the process
    before its `always` steps."""
    vio = stopping_app
    exits: list = []
    monkeypatch.setattr("voiceio.app.os._exit", exits.append)

    wedge = coreaudio[0] - audio_devices.WEDGED_AFTER_SECS   # an earlier stop

    def hotkey_stop() -> None:                       # the first shutdown step
        vio.recorder._stream = None                  # the fixture's MagicMock
        vio.recorder.open_stream()
        _hang(vio.recorder._stream)
        audio_devices._stuck.append(wedge)
    vio._hotkey.stop = hotkey_stop
    with caplog.at_level(logging.ERROR, logger="voiceio"):
        vio.run()
    audio_devices._stuck.remove(wedge)
    assert "audio stack wedged during shutdown:" in caplog.text
    vio._ibus.shutdown.assert_called_once()
    assert not (tmp_path / "pid").exists()
    assert exits == [0]                              # still stuck: no atexit


def test_a_read_aloud_that_hangs_ends_and_frees_the_audio(coreaudio, monkeypatch):
    """The output vanished: the write never returned, every later look for a
    new mic was skipped as "in use", and the mic never closed on battery."""
    from voiceio.tts.player import TTSPlayer
    stuck, stream = threading.Event(), MagicMock()
    stream.write.side_effect = lambda part: stuck.wait(5)
    monkeypatch.setattr(feedback, "open_output_stream", lambda samplerate: stream)
    player = TTSPlayer()
    t0 = time.monotonic()
    player.play(np.ones(50_000, dtype=np.int16), 16000)
    assert time.monotonic() - t0 < BOUND + 2 and not player.is_playing()
    assert audio_devices._users == 0
    coreaudio[0] += BOUND + 1
    assert audio_devices.stuck()            # no re-init frees its stream
    stream.close.assert_not_called()
    stuck.set()
    end = time.monotonic() + 2
    while audio_devices.stuck() and time.monotonic() < end:
        time.sleep(0.005)
    assert not audio_devices.stuck() and stream.write.call_count == 1
    while not stream.close.called and time.monotonic() < end:
        time.sleep(0.005)
    stream.close.assert_called_once()       # by the thread that was stuck
