"""The macOS shortcut listener over a stand-in for pynput's macOS backend
(tests/test_mac_real.py runs the real one)."""
from __future__ import annotations

import enum
import sys
import threading
import types

import pytest

from voiceio.hotkeys import pynput_backend
from voiceio.safelog import SystemProblem


class KeyCode:
    """pynput's: equal by character when both have one, else by key code."""

    def __init__(self, vk=None, char=None):
        self.vk, self.char = vk, char

    def __eq__(self, other):
        if not isinstance(other, KeyCode):
            return False
        if self.char is not None and other.char is not None:
            return self.char == other.char
        return self.vk == other.vk

    def __hash__(self):
        return hash(self.vk)

    from_vk = classmethod(lambda cls, vk, char=None: cls(vk, char))
    from_char = classmethod(lambda cls, char, vk=None: cls(vk, char))


Key = enum.Enum("Key", {name: KeyCode(vk) for name, vk in {
    "ctrl": 0x3B, "ctrl_l": 0x3B, "ctrl_r": 0x3E, "alt": 0x3A, "alt_l": 0x3A, "alt_r": 0x3D,
    "shift": 0x38, "shift_l": 0x38, "shift_r": 0x3C, "cmd": 0x37, "cmd_l": 0x37, "cmd_r": 0x36,
    "esc": 0x35, "enter": 0x24, "space": 0x31, "f5": 0x60}.items()})


class Listener(threading.Thread):
    """A thread that asks macOS for an event tap, and ends without one."""
    allowed = True
    made: list = []

    def __init__(self, on_press, on_release):
        super().__init__(daemon=True)
        self.on_press, self.on_release = on_press, on_release
        self._ready, self._halt = threading.Event(), threading.Event()
        self.made.append(self)

    def _create_event_tap(self):
        return types.SimpleNamespace(enabled=True) if self.allowed else None

    def run(self):
        tap = self._create_event_tap()
        self._ready.set()
        if tap is not None:
            self._halt.wait()

    def wait(self):
        self._ready.wait()

    def stop(self):
        self._halt.set()


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(pynput_backend.PynputHotkey, "_started", [])
    monkeypatch.setattr(Listener, "made", [])
    monkeypatch.setattr(Listener, "allowed", True)
    keyboard = types.SimpleNamespace(Listener=Listener, KeyCode=KeyCode, Key=Key)
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=keyboard))
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    yield
    for hotkey in list(pynput_backend.PynputHotkey._started):
        hotkey.stop()


def test_a_listener_macos_refuses_is_named_not_reported_as_ready(mac, monkeypatch):
    monkeypatch.setattr(Listener, "allowed", False)
    with pytest.raises(SystemProblem) as e:
        pynput_backend.PynputHotkey().start("ctrl+alt+v", lambda: None)
    assert "Input Monitoring" in str(e.value) and "Accessibility" in str(e.value)
    assert pynput_backend.PynputHotkey._started == []
