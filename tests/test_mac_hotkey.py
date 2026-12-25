"""The macOS shortcut listener over a stand-in for pynput's macOS backend
(tests/test_mac_real.py runs the real one)."""
from __future__ import annotations

import contextlib
import enum
import queue
import sys
import threading
import time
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

    def _handle_message(self, proxy, kind, event, refcon, injected):
        (self.on_press if kind == "down" else self.on_release)(event["key"])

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
AZERTY = {(0, 9): "v", (0, 18): "&", (0, 83): "1", (1, 83): "1"}    # 83: on the keypad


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


# ── a listener that keeps listening ──────────────────────────────────────

def test_a_slow_start_does_not_hold_up_the_listener(mac):
    """macOS switches off a listener whose callback is slow; the handler can
    wait 10 s for a Bluetooth microphone."""
    held, go, edges = threading.Event(), threading.Event(), []

    def press(at):
        held.set()
        go.wait(5)
        edges.append(("press", at))
    hotkey = pynput_backend.PynputHotkey()
    hotkey.start("alt_r", press, lambda at: edges.append(("release", at)))
    began = time.monotonic()
    _press(Key.alt_r)
    returned = time.monotonic()
    assert held.wait(5)
    end = time.monotonic() + 5      # the release comes out of its autorepeat window
    while hotkey._handlers._queue.empty() and time.monotonic() < end:
        time.sleep(0.005)
    go.set()
    hotkey._handlers._queue.put(None)
    hotkey._handlers._thread.join(2)
    assert returned - began < 1 and [edge for edge, _ in edges] == ["press", "release"]
    assert all(began <= at <= returned for _, at in edges)      # when the key moved


def test_a_handler_that_fails_does_not_end_the_shortcut(mac, monkeypatch):
    monkeypatch.setattr(pynput_backend, "DEBOUNCE_SECS", 0)
    monkeypatch.setattr(pynput_backend, "_AUTOREPEAT_SECS", 0.01)
    calls, ups = queue.SimpleQueue(), queue.SimpleQueue()

    def fail():
        calls.put(1)
        raise ValueError
    pynput_backend.PynputHotkey().start("alt_r", fail, lambda: ups.put(1))
    for _ in range(2):
        _press(Key.alt_r)
        assert calls.get(timeout=5) and ups.get(timeout=5)


@pytest.fixture
def quartz(monkeypatch):
    module = types.ModuleType("Quartz")
    module.CGEventTapIsEnabled = lambda tap: tap.enabled
    module.kCGEventSourceUserData = "mark"
    module.CGEventGetIntegerValueField = lambda event, field: event.get(field, 0)
    monkeypatch.setitem(sys.modules, "Quartz", module)
    told = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(title))
    return told


def test_voiceios_own_typing_neither_lets_go_nor_presses(mac, quartz, monkeypatch):
    from voiceio.typers.macos_keys import OURS
    monkeypatch.setattr(pynput_backend, "_AUTOREPEAT_SECS", 0.01)
    edges = []
    pynput_backend.PynputHotkey().start("ctrl+alt+v", lambda: edges.append("press"),
                                        lambda: edges.append("release"))

    def event(kind, key, mark=0):
        Listener.made[0]._handle_message(None, kind, {"key": key, "mark": mark}, None, True)
        time.sleep(0.03)

    def heard(expected):
        end = time.monotonic() + 5
        while len(edges) < len(expected) and time.monotonic() < end:
            time.sleep(0.005)
        return edges == expected
    for key in (Key.ctrl, Key.alt):
        event("down", key)
    event("down", KeyCode(9), OURS)
    assert heard([])
    event("down", KeyCode(9))
    event("up", KeyCode(9), OURS)       # a dictated "v" while the V is held
    assert heard(["press"])
    event("up", KeyCode(9))
    assert heard(["press", "release"])


def test_a_listener_restarted_while_the_key_is_held_lets_go(mac, quartz):
    edges = queue.SimpleQueue()
    pynput_backend.PynputHotkey().start("ctrl+alt+v", lambda: edges.put("press"),
                                        lambda: edges.put("release"))
    for key in (Key.ctrl, Key.alt, KeyCode(9)):
        Listener.made[0].on_press(key)
    Listener.made[0].tap.enabled = False
    pynput_backend.restart_dead_listeners()
    assert [edges.get(timeout=2), edges.get(timeout=2)] == ["press", "release"] and edges.empty()


def test_x11_sees_through_the_shift_of_a_shortcut(mac, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(pynput_backend, "_mac_listener", None)
    monkeypatch.setattr(pynput_backend.x11_keys, "follow", lambda *a: None)
    fired = threading.Event()
    pynput_backend.PynputHotkey().start("ctrl+shift+v", fired.set)
    _press(Key.ctrl, Key.shift, KeyCode(char="V"))
    assert fired.wait(2)


def test_a_listener_that_works_is_left_alone(mac, quartz):
    pynput_backend.PynputHotkey().start("ctrl+alt+v", lambda: None)
    pynput_backend.restart_dead_listeners()
    assert len(Listener.made) == 1


@pytest.mark.parametrize("how", ["switched off by macOS", "ended"])
def test_a_dead_listener_is_restarted_and_fires_again(mac, quartz, how):
    fired = threading.Event()
    pynput_backend.PynputHotkey().start("ctrl+alt+v", fired.set)
    first = Listener.made[0]
    if how == "ended":
        first.stop()
        first.join(2)
    else:
        first.tap.enabled = False
    pynput_backend.restart_dead_listeners()
    assert len(Listener.made) == 2 and quartz == []
    first.join(2)
    assert not first.is_alive()
    _press(Key.ctrl, Key.alt, KeyCode(9))
    assert fired.wait(2)


def test_a_listener_macos_keeps_refusing_is_told_once_and_retried(mac, quartz, monkeypatch):
    pynput_backend.PynputHotkey().start("ctrl+alt+v", lambda: None)
    Listener.made[0].tap.enabled = False
    monkeypatch.setattr(Listener, "allowed", False)
    for _ in range(3):
        pynput_backend.restart_dead_listeners()
    assert len(Listener.made) == 4 and quartz == ["VoiceIO: your shortcut stopped working"]
    monkeypatch.setattr(Listener, "allowed", True)      # granted again
    pynput_backend.restart_dead_listeners()
    pynput_backend.restart_dead_listeners()
    assert len(Listener.made) == 5 and len(pynput_backend.PynputHotkey._started) == 1


def test_the_shortcut_follows_the_layout(mac, quartz, monkeypatch):
    fired = threading.Event()
    pynput_backend.PynputHotkey().start("ctrl+alt+v", fired.set)
    _use_layout(monkeypatch, {})                # could not be read: no reason to move
    pynput_backend.restart_dead_listeners()
    assert len(Listener.made) == 1
    _use_layout(monkeypatch, DVORAK)
    pynput_backend.restart_dead_listeners()
    pynput_backend.restart_dead_listeners()
    assert len(Listener.made) == 2 and quartz == []
    _press(Key.ctrl, Key.alt, KeyCode(9))       # K there
    assert not fired.wait(0.1)
    _press(Key.ctrl, Key.alt, KeyCode(47))
    assert fired.wait(2)


def test_a_held_shortcut_does_not_move(mac, quartz, monkeypatch):
    pynput_backend.PynputHotkey().start("ctrl+alt+v", lambda: None, lambda: None)
    for key in (Key.ctrl, Key.alt, KeyCode(9)):
        Listener.made[0].on_press(key)
    _use_layout(monkeypatch, DVORAK)
    pynput_backend.restart_dead_listeners()
    assert len(Listener.made) == 1


def test_a_listener_still_starting_is_not_started_twice(mac, quartz):
    hotkey = pynput_backend.PynputHotkey()
    hotkey.start("ctrl+alt+v", lambda: None)
    Listener.made[0].tap.enabled = False
    hotkey._starter = threading.current_thread()
    assert hotkey.is_listening()


def test_the_watchdog_checks_the_listeners(mac, quartz):
    from unittest.mock import MagicMock

    from voiceio.config import Config
    from voiceio.watchdog import Watchdog
    pynput_backend.PynputHotkey().start("ctrl+alt+v", lambda: None)
    Listener.made[0].tap.enabled = False
    recorder = MagicMock()
    recorder.stream_health.return_value = (True, "")
    cfg = Config()
    cfg.tray.enabled = False
    Watchdog(cfg, decoder=MagicMock(), recorder=recorder, typers=MagicMock(), ibus=MagicMock(),
             session=lambda: None, is_idle=lambda: True, is_recording=lambda: False,
             on_decoder_failed=lambda: None, on_hotkey=lambda: None,
             shutdown=threading.Event()).check()
    assert len(Listener.made) == 2
