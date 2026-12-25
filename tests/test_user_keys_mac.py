"""The user's own keys on macOS, told apart from voiceio's by pynput's
`injected` flag (see activity.py and test_user_keys.py)."""
from __future__ import annotations

import collections
import enum
import sys
import time
import types

import pytest

from voiceio.hotkeys import activity, pynput_backend
from voiceio.typers import macos_keys

_NAMES = ("ctrl ctrl_l ctrl_r alt alt_l alt_r shift shift_l shift_r cmd cmd_l cmd_r esc left "
          "enter backspace f3 fn caps_lock media_volume_up").split()
Key = enum.Enum("Key", _NAMES)


class KeyCode(collections.namedtuple("KeyCode", "char vk", defaults=(None,))):
    @classmethod
    def from_char(cls, char):
        return cls(char)


class _Listener:
    """pynput's: calls on_press(key, injected) for every key, on every listener."""
    all: list = []
    failed: list = []

    def __init__(self, on_press, on_release):
        self.on_press, self.on_release = on_press, on_release
        self.all.append(self)

    def start(self):
        pass

    def wait(self):
        pass

    def is_alive(self):
        return self not in self.failed

    def stop(self):
        self.all.remove(self)


@pytest.fixture
def mac(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(activity, "_typed", float("-inf"))
    monkeypatch.setattr(activity, "_chord", float("-inf"))
    monkeypatch.setattr(activity, "_seen", collections.deque(maxlen=32))
    monkeypatch.setattr(pynput_backend.PynputHotkey, "_started", [])
    monkeypatch.setattr(_Listener, "all", [])
    keyboard = types.SimpleNamespace(Listener=_Listener, KeyCode=KeyCode, Key=Key)
    monkeypatch.setitem(sys.modules, "pynput", types.SimpleNamespace(keyboard=keyboard))
    monkeypatch.setitem(sys.modules, "pynput.keyboard", keyboard)
    monkeypatch.setattr(macos_keys, "key_code", {"v": 9}.get)


def _hotkeys(*combos):
    backends = [pynput_backend.PynputHotkey() for _ in combos]
    for backend, combo in zip(backends, combos):
        backend.start(combo, lambda: None)
    return backends


def _press(*keys, injected=(False,)):
    """Press the keys in turn, then let go; what activity makes of it."""
    t0 = time.monotonic() - 0.001
    for key in keys:
        for listener in list(_Listener.all):
            listener.on_press(key, *injected)
    for key in keys:
        for listener in list(_Listener.all):
            listener.on_release(key)
    return activity.typed_since(t0)


A, D, V = KeyCode("a", 0), KeyCode("d", 2), KeyCode("v", 9)


@pytest.mark.parametrize("keys, typed", [
    ((A,), True), ((Key.shift, KeyCode("A", 0)), True), ((Key.enter,), True), ((Key.left,), True),
    ((None,), True), ((Key.cmd, V), True), ((Key.ctrl, A), True),
    # Undecided until a command follows or not.
    ((Key.alt, D), None), ((Key.cmd, Key.shift, D), None), ((Key.cmd, Key.left), None),
    ((Key.f3,), None),
    ((Key.shift,), False), ((Key.cmd,), False), ((Key.caps_lock,), False),
    ((Key.media_volume_up,), False),
])
def test_what_a_key_counts_as(mac, keys, typed):
    _hotkeys("alt_r", "esc")
    assert _press(*keys) is typed


def test_voiceios_own_keys_and_hotkeys_do_not_count(mac):
    _hotkeys("alt_r", "ctrl+alt+v", "esc")
    assert _press(A, injected=(True,)) is False
    assert _press(A, injected=()) is False          # pynput before 1.8
    assert _press(Key.alt_r) is False
    assert _press(Key.ctrl, Key.alt, V) is False
    assert _press(Key.ctrl, Key.alt, KeyCode("√", 9)) is False
    assert _press(Key.esc) is False


def test_another_listener_takes_over(mac):
    first, second = _hotkeys("alt_r", "esc")
    first.stop()
    assert _press(Key.left) is True
    second.stop()
    assert pynput_backend.PynputHotkey._started == []


def test_a_listener_that_failed_does_not_report(mac, monkeypatch):
    first, _ = _hotkeys("alt_r", "esc")
    monkeypatch.setattr(_Listener, "failed", [first._listener])
    _Listener.all.remove(first._listener)
    assert _press(Key.left) is True


def test_on_x11_no_key_counts(mac, monkeypatch):
    # xdotool's keys come without a mark there.
    monkeypatch.setattr(sys, "platform", "linux")
    _hotkeys("ctrl+alt+v")
    assert _press(A) is False
