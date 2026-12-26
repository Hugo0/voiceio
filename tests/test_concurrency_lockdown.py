"""Regression tests for the concurrency lockdown + IBus good-citizenship work.

Covers:
  #1 IBus input-source is never re-forced while IDLE; mid-record switch-away
     falls back to clipboard instead of fighting the user.
  #2 IBus deactivation is generation-checked and restores the user's source.
  #3 Watchdog typer/platform mutation goes through lock-guarded, IDLE-gated
     swap helpers.
  #8 SIGTERM runs the same shutdown path as Ctrl-C.
  #9 Shutdown always ends: a stuck step is named in the log and the process
     exits anyway; SIGUSR1 dumps every thread's stack to the log dir.
 #10 A daemon that starts while the old one stops waits for its PID lock
     instead of quitting as "already running" (12-03).
"""
from __future__ import annotations

import faulthandler
import logging
import os
import signal
import sys
import threading
import time
from unittest.mock import MagicMock, patch

import pytest

from voiceio.config import Config
from voiceio.typers.base import TyperBackend


def _make_app(typer_name="clipboard"):
    """VoiceIO with mocked backends; typer.name configurable."""
    mock_hotkey = MagicMock()
    mock_hotkey.name = "socket"
    mock_typer = MagicMock(spec=TyperBackend)
    mock_typer.name = typer_name

    with patch("voiceio.app.hotkey_chain.select", return_value=mock_hotkey), \
         patch("voiceio.app.typer_chain.select", return_value=mock_typer), \
         patch("voiceio.app.build_decoder", return_value=MagicMock()), \
         patch("voiceio.app.plat.detect") as mock_detect:
        mock_detect.return_value = MagicMock(
            display_server="wayland", desktop="gnome", is_gnome=True,
        )
        from voiceio.app import VoiceIO
        vio = VoiceIO(Config())
    mock_stream = MagicMock()
    mock_stream.active = True
    mock_stream.closed = False
    mock_stream.stopped = False
    vio.recorder._stream = mock_stream
    vio.recorder._last_callback_time = time.monotonic()
    return vio


# ── Fix #3: lock-guarded, IDLE-gated swaps ──────────────────────────────

class TestGuardedSwaps:
    def test_swap_typer_only_when_idle(self):
        from voiceio.app import _State
        vio = _make_app()
        new = MagicMock(spec=TyperBackend)
        new.name = "ydotool"

        vio._state = _State.RECORDING
        assert vio._typers.swap_typer(new, "test") is False
        assert vio._typers.typer is not new  # not swapped mid-recording

        vio._state = _State.IDLE
        assert vio._typers.swap_typer(new, "test") is True
        assert vio._typers.typer is new

    def test_no_typer_swap_while_batch_output_in_flight(self):
        """Batch mode is IDLE before its thread types: a swap then would
        commit through an IBus source never claimed for that recording."""
        from voiceio.app import _State
        vio = _make_app()
        new = MagicMock(spec=TyperBackend)
        new.name = "ibus"
        vio._state = _State.IDLE
        started, release = threading.Event(), threading.Event()
        vio._outputs.run(lambda: (started.set(), release.wait(5)))
        assert started.wait(5)
        assert vio._typers.swap_typer(new, "test") is False
        release.set()
        for _ in range(100):
            if not vio._outputs.running:
                break
            time.sleep(0.01)
        assert vio._typers.swap_typer(new, "test") is True

    def test_swap_platform_only_when_idle(self):
        from voiceio.app import _State
        vio = _make_app()
        original = vio.platform
        new_platform = MagicMock(desktop="kde")

        vio._state = _State.FINALIZING
        assert vio._typers.swap_platform(new_platform) is False
        assert vio.platform is original

        vio._state = _State.IDLE
        assert vio._typers.swap_platform(new_platform) is True
        assert vio.platform is new_platform

    def test_health_upkeep_skipped_when_not_idle(self):
        """A health check must not run typer upkeep during a live recording."""
        from voiceio.app import _State
        vio = _make_app()
        vio._state = _State.RECORDING
        vio.decoder.healthy.return_value = True
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.cfg.tray.enabled = False
        vio._typers.health_upkeep = MagicMock()
        vio._watchdog.check()
        vio._typers.health_upkeep.assert_not_called()


# ── Fix #2: generation-checked deactivation + source restore ─────────────
# (Generation semantics and the restore itself live in IBusSession — see
# tests/test_ibus_session.py. Here: the app hands it the right generation.)

class TestIBusDeactivation:
    def test_release_uses_the_daemon_recording_id(self):
        vio = _make_app(typer_name="ibus")
        vio._recording = 6
        with patch("voiceio.ibus.session.threading.Thread") as MockThread:
            vio._ibus._wanted = 1  # a live claim
            vio._ibus.release(5)  # a newer recording already started
            MockThread.assert_not_called()
            vio._ibus.release(6)
            MockThread.assert_called_once()

    def test_release_noop_without_claim(self):
        """Non-IBus typers never claim, so their releases do nothing."""
        vio = _make_app(typer_name="clipboard")
        with patch("voiceio.ibus.session.threading.Thread") as MockThread:
            vio._ibus.release(vio._generation)
            MockThread.assert_not_called()

    def test_do_stop_does_not_deactivate_synchronously(self):
        """Fix #2: deactivation is deferred to after the final commit, not run
        inside _do_stop (which would race the finalizer's commit)."""
        from voiceio.app import _State
        vio = _make_app(typer_name="ibus")
        vio._ibus = MagicMock()
        vio._state = _State.RECORDING
        vio._record_start = time.monotonic() - 2
        # Give the recorder something to return so a finalizer is spawned.
        vio.recorder.stop = MagicMock(return_value=None)
        vio._session = MagicMock()
        with patch("voiceio.app.threading.Thread"):
            vio._do_stop()
        # For the streaming path the finalizer owns deactivation, so _do_stop
        # itself must not have called it.
        vio._ibus.release.assert_not_called()


# ── Fix #1: no re-force while IDLE; mid-record fallback ──────────────────

class TestIBusGoodCitizen:
    def _idle_healthy_ibus(self):
        from voiceio.app import _State
        vio = _make_app(typer_name="ibus")
        vio._state = _State.IDLE
        vio.decoder.healthy.return_value = True
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.cfg.tray.enabled = False
        vio._typers.health_upkeep = MagicMock()
        vio._ibus._proc = MagicMock()
        vio._ibus._proc.poll.return_value = None  # alive
        vio._ibus.ping = MagicMock(return_value=True)  # responsive
        vio._ibus._fixed_sources = MagicMock()
        return vio

    def test_idle_never_touches_input_source(self):
        vio = self._idle_healthy_ibus()
        vio._ibus.hijacked = MagicMock()
        vio._watchdog.check()
        # A responsive engine while IDLE => no source re-forcing at all.
        assert vio._ibus._fixed_sources.method_calls == []
        vio._ibus.hijacked.assert_not_called()

    def test_recording_watches_for_hijack(self):
        from voiceio.app import _State
        vio = self._idle_healthy_ibus()
        vio._state = _State.RECORDING
        vio._ibus.hijacked = MagicMock(return_value=False)
        vio._watchdog.check()
        vio._ibus.hijacked.assert_called_once()

    def _recording_with_claim(self, switched_away: bool):
        from voiceio.app import _State
        vio = self._idle_healthy_ibus()
        vio._state = _State.RECORDING
        sources = vio._ibus._fixed_sources
        sources.switched_away.return_value = switched_away
        vio._ibus._wanted, vio._ibus._claimer = vio._generation, sources
        vio._session = MagicMock()
        return vio

    def test_hijack_falls_back_to_clipboard(self):
        vio = self._recording_with_claim(switched_away=True)
        with patch("voiceio.typers.clipboard.ClipboardTyper", return_value=MagicMock()):
            vio._watchdog.check()
        vio._session.set_typer.assert_called_once()

    def test_hijack_is_idempotent(self):
        vio = self._recording_with_claim(switched_away=True)
        with patch("voiceio.typers.clipboard.ClipboardTyper", return_value=MagicMock()):
            vio._watchdog.check()
            vio._session.set_typer.reset_mock()
            vio._watchdog.check()  # already fell back
        vio._session.set_typer.assert_not_called()

    def test_no_hijack_when_still_on_voiceio(self):
        vio = self._recording_with_claim(switched_away=False)
        vio._watchdog.check()
        vio._session.set_typer.assert_not_called()


# ── Fix #8: SIGTERM shutdown wiring ─────────────────────────────────────

class TestSigterm:
    def test_run_registers_sigterm(self, monkeypatch, tmp_path):
        import signal as _signal
        vio = _make_app(typer_name="clipboard")

        import voiceio.config as vcfg
        monkeypatch.setattr(vcfg, "PID_PATH", tmp_path / "pid")
        monkeypatch.setattr(vcfg, "LOG_DIR", tmp_path / "logs")
        monkeypatch.setattr("voiceio.pidlock.lock_pid_file", lambda fd: None)
        # Neutralize anything that could touch the real session/system.
        monkeypatch.setattr("voiceio.platform.import_graphical_env", lambda: None)
        monkeypatch.setattr("voiceio.platform.redetect", lambda: vio.platform)
        vio._ibus = vio._typers._ibus = MagicMock()
        vio._typers.try_upgrade = MagicMock()
        vio.cfg.tray.enabled = False
        vio.cfg.feedback.sound_enabled = False
        vio._hotkey = MagicMock()
        vio._socket = None
        vio._tts_hotkey = None

        handlers = {}
        monkeypatch.setattr(
            "voiceio.app.signal.signal",
            lambda sig, handler: handlers.__setitem__(sig, handler),
        )

        vio._shutdown.set()  # make run()'s wait return immediately
        vio.run()

        assert _signal.SIGTERM in handlers
        # Invoking the handler must trigger the shared shutdown path.
        vio._shutdown.clear()
        handlers[_signal.SIGTERM]()
        assert vio._shutdown.is_set()
        vio._ibus.shutdown.assert_called_once()  # same cleanup path


# ── #9: shutdown always ends ─────────────────────────────────────────────

@pytest.fixture
def stopping_app(monkeypatch, tmp_path):
    """A VoiceIO whose run() goes straight to its cleanup, touching nothing real."""
    vio = _make_app()
    import voiceio.config as vcfg
    monkeypatch.setattr(vcfg, "PID_PATH", tmp_path / "pid")
    monkeypatch.setattr(vcfg, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr("voiceio.pidlock.lock_pid_file", lambda fd: None)
    monkeypatch.setattr("voiceio.platform.import_graphical_env", lambda: None)
    monkeypatch.setattr("voiceio.platform.redetect", lambda: vio.platform)
    monkeypatch.setattr("voiceio.app.signal.signal", lambda sig, handler: None)
    vio._ibus = vio._typers._ibus = MagicMock()
    vio._typers.try_upgrade = MagicMock()
    vio.cfg.tray.enabled = False
    vio.cfg.bubble.enabled = False
    vio.cfg.feedback.sound_enabled = False
    vio._hotkey = MagicMock()
    vio._socket = None
    vio._tts_hotkey = None
    vio._shutdown.set()
    yield vio
    if hasattr(signal, "SIGUSR1"):
        faulthandler.unregister(signal.SIGUSR1)


def _stuck_past_the_deadline(monkeypatch, released: threading.Event):
    """A step that hangs, and the deadline comes just then: with a short real
    one, a busy machine was still at an earlier step."""
    due = []

    class Deadline:
        def __init__(self, timeout, function):
            due.append(function)

        def start(self):
            pass
        cancel = start
    monkeypatch.setattr("voiceio.app.threading.Timer", Deadline)

    def step():
        threading.Thread(target=due[-1], daemon=True).start()
        released.wait(10)
    return step


class TestBoundedShutdown:
    def test_a_stuck_step_is_named_and_the_process_exits(self, stopping_app, monkeypatch,
                                                         caplog):
        """launchd and systemd wait for the daemon to exit: a cleanup step that
        never returns (the bubble helper that would not quit) must not hold it."""
        vio = stopping_app
        exits: list[int] = []
        released = threading.Event()

        def exit_(code: int) -> None:   # the real one ends the process here
            exits.append(code)
            released.set()

        vio.decoder.close = _stuck_past_the_deadline(monkeypatch, released)
        monkeypatch.setattr("voiceio.app.os._exit", exit_)
        with caplog.at_level(logging.ERROR, logger="voiceio"):
            vio.run()
        assert exits == [1]
        assert "step 'decoder' still running after 10s" in caplog.text

    def test_a_stuck_step_still_restores_ibus_and_the_pid_file(self, stopping_app, monkeypatch,
                                                               tmp_path):
        """The IBus restore comes last: a hung step before it must not leave
        the input source on the voiceio engine."""
        vio = stopping_app
        exits: list[int] = []
        released = threading.Event()

        def exit_(code: int) -> None:   # the real one ends the process here
            exits.append((code, vio._ibus.shutdown.called, (tmp_path / "pid").exists()))
            released.set()

        vio.decoder.close = _stuck_past_the_deadline(monkeypatch, released)
        monkeypatch.setattr("voiceio.app.os._exit", exit_)
        vio.run()
        assert exits == [(1, True, False)]   # restored before the exit
        vio._ibus.shutdown.assert_called_once()

    def test_a_clean_shutdown_runs_every_step_and_is_never_forced(self, stopping_app,
                                                                  monkeypatch, tmp_path):
        vio = stopping_app
        exits: list[int] = []
        # A generous margin: on a loaded CI runner even an all-mock cleanup
        # chain can take >0.2s, and the point is only that the timer is
        # cancelled, not how fast the steps run.
        monkeypatch.setattr("voiceio.app._SHUTDOWN_TIMEOUT_SECS", 2.0)
        monkeypatch.setattr("voiceio.app.os._exit", exits.append)
        vio.run()
        time.sleep(2.4)                 # past the deadline: a live timer would fire
        assert exits == []
        vio._hotkey.stop.assert_called_once()
        vio._ibus.shutdown.assert_called_once()
        assert not (tmp_path / "pid").exists()   # the last step ran

    @pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="no SIGUSR1 on Windows")
    def test_sigusr1_writes_every_thread_stack_to_the_log_dir(self, stopping_app, tmp_path):
        stopping_app.run()
        os.kill(os.getpid(), signal.SIGUSR1)
        stacks = tmp_path / "logs" / "stacks.log"
        deadline = time.monotonic() + 2
        while "test_concurrency_lockdown.py" not in stacks.read_text():
            assert time.monotonic() < deadline, "no Python stack written"
            time.sleep(0.05)

    def test_a_stuck_audio_stop_exits_without_sounddevices_atexit(self, stopping_app,
                                                                   monkeypatch):
        """Its Pa_Terminate would wait on the abandoned stream forever."""
        from voiceio import audio_devices
        monkeypatch.setattr(audio_devices, "_stuck", [0.0])
        exits: list[int] = []
        monkeypatch.setattr("voiceio.app.os._exit", exits.append)
        stopping_app.run()
        assert exits == [0]
        stopping_app._ibus.shutdown.assert_called_once()   # the cleanup ran first


# ── #10: a daemon that starts while the old one stops ───────────────────

@pytest.fixture
def pid_holder(monkeypatch, tmp_path):
    """The old daemon: holds the PID lock on its own open file."""
    import fcntl

    from voiceio import config
    monkeypatch.setattr(config, "PID_PATH", tmp_path / "pid")
    fd = open(tmp_path / "pid", "a")
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    yield fd
    fd.close()


@pytest.mark.skipif(sys.platform == "win32", reason="the PID lock is flock")
class TestStartWhileStopping:
    def test_a_start_waits_for_a_stopping_daemon(self, pid_holder, tmp_path):
        from voiceio import config
        vio = _make_app()
        config.STATE_PATH.write_text(config.STATE_STOPPING)
        locked: list[bool] = []
        starter = threading.Thread(target=lambda: locked.append(vio._lock_pid_file()))
        starter.start()
        starter.join(0.5)
        assert starter.is_alive()               # waits instead of quitting
        (tmp_path / "pid").unlink()             # the old daemon's release, in order
        pid_holder.close()
        starter.join(2)
        assert locked == [True]
        assert os.fstat(vio._pid_fd.fileno()).st_ino == (tmp_path / "pid").stat().st_ino
        vio._pid_fd.close()

    def test_a_running_daemon_is_not_waited_for(self, pid_holder):
        from voiceio import config
        vio = _make_app()
        config.STATE_PATH.write_text("idle")
        t0 = time.monotonic()
        assert vio._lock_pid_file() is False
        assert time.monotonic() - t0 < 2.0      # a wait would be _PID_LOCK_WAIT_SECS (30 s); slow CI runners take ~0.4 s

    def test_a_daemon_stuck_stopping_is_waited_for_only_so_long(self, pid_holder,
                                                                monkeypatch, caplog):
        from voiceio import config
        vio = _make_app()
        config.STATE_PATH.write_text(config.STATE_STOPPING)
        monkeypatch.setattr("voiceio.app._PID_LOCK_WAIT_SECS", 0.3)
        with caplog.at_level(logging.ERROR, logger="voiceio"):
            assert vio._lock_pid_file() is False
        assert "still stopping after 0s" in caplog.text

    def test_shutdown_says_stopping_until_the_lock_is_free(self, stopping_app, tmp_path):
        from voiceio import config
        from voiceio.app import _State
        vio = stopping_app
        seen: list[str] = []

        def hotkey_stop() -> None:
            vio._publish_state(_State.IDLE)     # a finalizer that ends meanwhile
            seen.append(config.STATE_PATH.read_text())
        vio._hotkey.stop = hotkey_stop
        vio.run()
        assert seen == [config.STATE_STOPPING]
        assert not config.STATE_PATH.exists() and not (tmp_path / "pid").exists()

    def test_the_new_daemons_state_survives_the_old_ones_exit(self, stopping_app):
        """The new daemon can take the lock between the old one's unlock and
        its state file cleanup: the old one must not delete the new state."""
        from voiceio import config
        vio = stopping_app
        real_close = vio._ibus.shutdown

        def new_daemon_starts() -> None:
            real_close()
            config.STATE_PATH.write_text("idle")   # published by the new daemon
        vio._ibus.shutdown = new_daemon_starts
        vio.run()
        assert config.STATE_PATH.read_text() == "idle"
