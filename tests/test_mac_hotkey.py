"""The macOS shortcut listener over a stand-in for pynput's macOS backend
(tests/test_mac_real.py runs the real one)."""
from __future__ import annotations

import contextlib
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


# What a key types, per (UCKeyTranslate modifier state, key code): 0 is no
# modifier, 1 Command. Only the keys these tests need.
QWERTY = {(0, 9): "v", (0, 47): ".", (0, 18): "1", (0, 83): "1"}
DVORAK = {(0, 47): "v", (0, 9): "k"}
RUSSIAN = {(0, 9): "м", (1, 9): "v"}
AZERTY = {(0, 9): "v", (0, 18): "&"}


def _use_layout(monkeypatch, keys):
    darwin = types.ModuleType("pynput._util.darwin")
    darwin.keycode_context = contextlib.nullcontext
    darwin.keycode_to_string = lambda _, code, modifiers=0: keys.get((modifiers, code), "")
    vks = types.ModuleType("pynput._util.darwin_vks")
    vks.SYMBOLS = {9: "v", 18: "1", 47: ".", 83: "1"}
    monkeypatch.setitem(sys.modules, "pynput._util.darwin", darwin)
    monkeypatch.setitem(sys.modules, "pynput._util.darwin_vks", vks)


@pytest.fixture
def mac(monkeypatch):
    _use_layout(monkeypatch, QWERTY)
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


# ── which key it is ──────────────────────────────────────────────────────

def _press(*keys):
    for key in keys:
        Listener.made[-1].on_press(key, False)
    for key in keys:
        Listener.made[-1].on_release(key)


def _fires(combo, *keys) -> bool:
    fired = threading.Event()
    hotkey = pynput_backend.PynputHotkey()
    hotkey.start(combo, fired.set)
    try:
        _press(*keys)
        return fired.wait(0.2)
    finally:
        hotkey.stop()


@pytest.mark.parametrize("char", ["v", "√", None, "◊"])
@pytest.mark.parametrize("combo", ["ctrl+alt+v", "Control + Option + V"])
def test_the_default_fires_whatever_character_macos_reports(mac, combo, char):
    """pynput gives "v" for a control character, else what macOS says."""
    assert _fires(combo, Key.ctrl, Key.alt, KeyCode(9, char))


def test_option_v_fires_and_another_key_does_not(mac):
    assert _fires("option+v", Key.alt, KeyCode(9, "√"))
    assert not _fires("option+v", Key.alt, KeyCode(47, "v"))
    assert not _fires("ctrl+alt+v", Key.alt, KeyCode(9, "√"))


@pytest.mark.parametrize("layout, combo, code", [
    (DVORAK, "ctrl+alt+v", 47), (RUSSIAN, "ctrl+alt+v", 9), ({}, "ctrl+alt+v", 9),
    (AZERTY, "ctrl+alt+1", 18), (QWERTY, "ctrl+alt+1", 18),     # not the keypad's
])
def test_the_key_is_where_the_layout_has_it(mac, monkeypatch, layout, combo, code):
    _use_layout(monkeypatch, layout)
    assert _fires(combo, Key.ctrl, Key.alt, KeyCode(code))


@pytest.mark.parametrize("combo, keys", [
    ("cmd+shift+d", None), ("command+option+space", (Key.cmd, Key.alt, Key.space)),
    ("ctrl+shift+return", (Key.ctrl, Key.shift, Key.enter)), ("alt_r", (Key.alt_r,)),
    ("right option", (Key.alt_r,)), ("f5", (Key.f5,)), ("esc", (Key.esc,)),
])
def test_mac_words_name_the_keys(mac, monkeypatch, combo, keys):
    _use_layout(monkeypatch, {(0, 2): "d"})
    assert _fires(combo, *(keys or (Key.cmd, Key.shift, KeyCode(2, "d"))))


@pytest.mark.parametrize("combo", ["ctrl+banana", "hyper+v", "ctrl+", "ctrl+é"])
def test_an_unknown_key_says_so(mac, combo):
    with pytest.raises(SystemProblem, match="voiceio setup"):
        pynput_backend.PynputHotkey().start(combo, lambda: None)
