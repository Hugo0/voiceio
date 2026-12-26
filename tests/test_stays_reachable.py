"""The shortcut never dies without a word: restarts of a hung audio stack, and
a keyboard that was not there at the start."""
from __future__ import annotations

import os
import sys
import time
from unittest.mock import MagicMock

import pytest
from test_robustness import _make_vio

from voiceio import app, config, feedback
from voiceio.hotkeys import evdev


@pytest.fixture
def started(monkeypatch, tmp_path):
    """Run a daemon that ends at once; gives what it told, and its mic hold."""
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config, "PID_PATH", tmp_path / "pid")
    told = []
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: told.append(title))
    monkeypatch.setattr("voiceio.telemetry.start", lambda *a: None)
    monkeypatch.setattr("signal.signal", lambda *a: None)

    def run():
        told.clear()
        vio, _, _ = _make_vio()
        for part in ("_typers", "_ibus", "_watchdog", "_idle_audio", "_quiet"):
            setattr(vio, part, MagicMock())
        vio.cfg.tray.enabled = vio.cfg.bubble.enabled = False
        vio._recovery.orphans = lambda: None
        vio._shutdown.set()
        vio.run()
        return list(told), vio._idle_audio.start.call_args.kwargs["hold_secs"]
    yield run
    from voiceio import audio_devices
    audio_devices.set_before_restart(None)
    audio_devices._shutting_down = False


def test_a_hung_audio_stack_is_told_once_and_then_left_alone(started):
    assert started() == ([], 0)
    app._note_restart()
    assert started() == (["VoiceIO restarted"], 0)      # tries the mic at once
    app._note_restart()
    held = []
    for _ in range(4):      # longer each time: 5 starts in 300 s would be the last
        held.append(started()[1])
        app._note_restart()
    assert held == [60, 120, 180, 180]
    old = time.time() - app._RESTART_SERIES_SECS - 1
    os.utime(config.LOG_DIR / "restarts", (old, old))
    assert started() == ([], 0)
    app._note_restart()
    assert started() == (["VoiceIO restarted"], 0)


def test_the_restart_is_noted(monkeypatch, tmp_path):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    vio, _, _ = _make_vio()
    vio._ibus, vio._release_pid_file = MagicMock(), MagicMock()
    vio._before_restart()
    assert app._recent_restarts() == 1


class _Key:
    readable, broken, made = False, False, []
    name = "evdev"

    def __init__(self):
        self.started = None
        self.made.append(self)

    def can_read(self):
        return self.readable

    def start(self, combo, *handlers):
        if self.broken:
            raise ValueError("Unknown key")
        self.started = combo


@pytest.fixture
def on_socket(monkeypatch):
    monkeypatch.setattr(evdev, "EvdevHotkey", _Key)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(_Key, "made", [])
    vio, _, _ = _make_vio()
    vio._typers = MagicMock()
    vio._tts_engine, vio._tts_hotkey = MagicMock(), None
    vio.cfg.hotkey.cancel_key = "f9"
    return vio


def test_a_daemon_on_the_socket_takes_the_key_once_it_can(on_socket, monkeypatch):
    vio = on_socket
    control = vio._hotkey
    vio._watchdog.check()
    assert vio._hotkey is control and vio._socket is None
    monkeypatch.setattr(_Key, "readable", True)
    vio._watchdog.check()
    assert vio._hotkey.started == vio.cfg.hotkey.key and vio._socket is control
    assert vio._tts_hotkey.started == vio.cfg.tts.hotkey and vio._cancel_hotkey.started == "f9"
    control.stop.assert_not_called()
    made = len(_Key.made)
    vio._watchdog.check()
    assert len(_Key.made) == made


def test_a_socket_chosen_by_the_user_or_an_unknown_key_is_left_alone(on_socket, monkeypatch):
    vio = on_socket
    control = vio._hotkey
    monkeypatch.setattr(_Key, "readable", True)
    vio.cfg.hotkey.backend = "socket"
    vio._watchdog.check()
    assert _Key.made == []
    vio.cfg.hotkey.backend = "auto"
    monkeypatch.setattr(_Key, "broken", True)
    vio._watchdog.check()
    vio._watchdog.check()
    assert vio._hotkey is control and len(_Key.made) == 1   # not every 10 s
