"""A key of the user's during a dictation ends corrections: their BackSpaces
count on voiceio's own words being right before the cursor."""
from __future__ import annotations

import collections
import sys
import time

import pytest

from test_evdev_hotplug import _FakeDevice, _FakeEvent, _make_fake_evdev
from voiceio.display import TypedText
from voiceio.hotkeys import activity, evdev
from voiceio.hotkeys.evdev import _Combo
from voiceio.hotkeys.socket_backend import SocketHotkey

A, V, D, TAB, ENTER, LEFT, ESC = 30, 47, 32, 15, 28, 105, 1
CTRL, ALT, SUPER, SHIFT = 29, 56, 125, 42
F9, NUM, VOLUME, PASTE, KEYPAD_COMMA, CLICK = 67, 69, 114, 135, 121, 272


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(activity, "_typed", float("-inf"))
    monkeypatch.setattr(activity, "_chord", float("-inf"))
    monkeypatch.setattr(activity, "_seen", collections.deque(maxlen=32))
    monkeypatch.setattr(activity, "_clicks", collections.deque(maxlen=8))
    monkeypatch.setattr(_Combo, "_all", set())
    monkeypatch.setattr("voiceio.display.DELETE_SETTLE_SECS", 0)


def _kind(combo, *codes):
    """Press the keys down in turn on one keyboard, then let go; what the
    last one counted as."""
    for code in codes:
        combo.feed(code, 1, time.monotonic(), "kbd")
        kind = combo.kind(code, 1, "kbd")
    for code in codes:
        combo.feed(code, 0, time.monotonic(), "kbd")
        assert combo.kind(code, 0, "kbd") is None
    return kind


@pytest.mark.parametrize("codes, kind", [
    ((A,), "typed"), ((SHIFT, A), "typed"), ((ENTER,), "typed"), ((LEFT,), "typed"),
    ((TAB,), "typed"), ((PASTE,), "typed"), ((KEYPAD_COMMA,), "typed"), ((CLICK,), "typed"),
    ((CTRL, A), "typed"), ((CTRL, SHIFT, A), "chord"), ((CTRL, LEFT), "chord"), ((ALT, LEFT), "chord"), ((SUPER, V), "chord"), ((CTRL, ALT, A), "chord"),
    ((F9,), "chord"), ((NUM,), "other"), ((58,), "chord"), ((VOLUME,), "other"),
    ((SHIFT,), None), ((CTRL,), None), ((SUPER,), None),
])
def test_what_a_key_counts_as(codes, kind):
    assert _kind(_Combo(V, [{CTRL}, {SHIFT}]), *codes) == kind


def test_no_hotkey_of_voiceios_counts_whichever_listener_sees_it():
    dictate, cancel = _Combo(V, [{CTRL, 97}]), _Combo(ESC, [])
    for listener in (dictate, cancel):
        assert _kind(listener, CTRL, V) == "other"
        assert _kind(listener, ESC) == "other"
        assert _kind(listener, V) == "typed"        # without its Ctrl it is a letter


class _Field:
    """A text field, the cursor at its end."""
    name = "field"

    def __init__(self):
        self.text = ""

    def type_text(self, text):
        self.text += text

    def delete_chars(self, n):
        self.text = self.text[:-n]


def _dictated(field, probe=lambda: "A"):
    display = TypedText(field, focus_probe=probe)
    display.apply("the red fax jumps")
    display.apply("the red fax jumps")
    assert field.text == "the red fax jumps"
    return display


def _command():
    """What a `voiceio toggle` run by a desktop shortcut does."""
    s = SocketHotkey()
    s._last_trigger = {}
    s.handle("toggle", lambda: None)
    s._dispatch("toggle")


@pytest.mark.parametrize("window", ["A", None])
def test_after_a_key_of_the_users_nothing_is_deleted(window):
    field = _Field()
    display = _dictated(field, lambda: window)
    field.type_text("!")
    activity.note_key(time.monotonic(), "!")
    display.apply("the red fox jumps over", final=True)
    assert field.text == "the red fax jumps! over"


def test_a_key_before_the_dictation_does_not_matter():
    field = _Field()
    activity.note_key(time.monotonic(), "a")
    display = _dictated(field)
    display.apply("the red fox jumps", final=True)
    assert field.text == "the red fox jumps"


def test_a_key_pressed_during_the_look_at_focus_counts():
    field, press = _Field(), []

    def probe():
        if press:
            activity.note_key(time.monotonic(), "left")
        return "A"
    display = _dictated(field, probe)
    press.append(1)
    display.apply("the red fox jumps", final=True)
    assert field.text == "the red fax jumps"


@pytest.mark.parametrize("shortcut", ["alt+d", "hotkey"])
def test_a_key_right_before_the_shortcut_that_stops_counts(shortcut):
    field = _Field()
    display = _dictated(field)
    field.type_text("!")
    activity.note_key(time.monotonic(), "!")
    if shortcut == "alt+d":
        activity.note_key(time.monotonic(), "alt+d", chord=True)
    else:
        activity.note_other("hotkey")
    _command()
    display.apply("the red fox jumps", final=True)
    assert field.text == "the red fax jumps!"


def test_a_paste_right_before_the_hotkey_counts():
    t0 = time.monotonic() - 1
    activity.note_key(time.monotonic(), "ctrl+v", chord=True)
    activity.note_other("f9")
    _command()
    assert activity.typed_since(t0) is True


def test_the_shortcut_that_stops_costs_no_correction():
    # A draft arrives between the key and its command, and two listeners see
    # the key, one of them late.
    field = _Field()
    display = _dictated(field)
    activity.note_key(time.monotonic(), "alt+d", chord=True)
    display.apply("the red fox jumps over")
    display.apply("the red fox jumps over")
    assert field.text.startswith("the red fax jumps")   # undecided: nothing deleted
    _command()
    activity.note_key(time.monotonic(), "alt+d", chord=True)
    display.apply("the red fox jumps over", final=True)
    assert field.text == "the red fox jumps over"


def test_a_chord_no_command_follows_was_editing(monkeypatch):
    t0 = time.monotonic() - 1
    activity.note_key(time.monotonic(), "ctrl+v", chord=True)
    assert activity.typed_since(t0) is None
    monkeypatch.setattr(activity, "COMMAND_SECS", 0)
    assert activity.typed_since(t0) is True


def _tray():
    from types import SimpleNamespace

    from voiceio.app import VoiceIO
    toggled = []
    VoiceIO.on_tray_click(SimpleNamespace(on_hotkey=lambda: toggled.append(1)))
    assert toggled


def test_the_tray_click_that_stops_costs_no_correction():
    now = time.monotonic()
    activity.note_click(now, 15)
    _tray()
    assert activity.typed_since(now - 1) is False


def test_nor_does_the_click_that_opened_the_trays_menu():
    now = time.monotonic()
    activity.note_click(now - 5, 15)
    assert activity.typed_since(now - 9) is None    # the menu may still be open
    activity.note_click(now, 45)
    _tray()
    assert activity.typed_since(now - 9) is False


@pytest.mark.parametrize("before", [
    lambda at: activity.note_click(at, 300),            # into the text
    lambda at: activity.note_click(at - 9.5, 15),       # long before the menu
    lambda at: activity.note_key(at, "ctrl+left", chord=True),
    lambda at: activity.note_key(at, "a"),
])
def test_the_tray_forgives_nothing_else(before):
    now = time.monotonic()
    before(now - 3)
    activity.note_click(now, 45)
    _tray()
    assert activity.typed_since(now - 60) is True


def test_a_click_into_text_at_the_edge_then_one_on_the_icon():
    now = time.monotonic()
    activity.note_click(now - 3, 40)
    activity.note_click(now, 15)
    _tray()
    assert activity.typed_since(now - 9) is None    # nothing is deleted
    activity.note_key(now, "a")
    assert activity.typed_since(now - 9) is True


def test_a_tray_click_nobody_saw_leaves_a_chord_alone():
    """Wayland: voiceio sees no clicks there."""
    now = time.monotonic()
    activity.note_key(now, "ctrl+left", chord=True)
    _tray()
    assert activity.typed_since(now - 1) is None


def test_a_click_into_the_text_before_the_shortcut_counts():
    now = time.monotonic()
    activity.note_click(now, 300)
    activity.note_key(now, "super+v", chord=True)
    activity.was_command()
    assert activity.typed_since(now - 1) is True


def test_no_click_is_lost_among_many():
    now = time.monotonic()
    for i in range(9):
        activity.note_click(now + i / 1000, 300)
    assert activity.typed_since(now - 1) is True


@pytest.mark.parametrize("command", ["no such command", "release"])
def test_a_command_no_key_press_sends_changes_nothing(command):
    t0 = time.monotonic() - 1
    activity.note_key(time.monotonic(), "alt+left", chord=True)
    s = SocketHotkey()
    s.handle("release", lambda: None)
    s._dispatch(command)
    assert activity.typed_since(t0) is None


def _listen(monkeypatch, tmp_path, keyboards, until, *, events=None, unplug=None):
    """Type an A on the last of `keyboards`, listened to for real; first
    `unplug` that one of them."""
    registry = {}
    for i, name in enumerate(keyboards):
        node = tmp_path / f"event{i}"
        node.write_text("kbd")
        registry[str(node)] = _FakeDevice(str(node), is_keyboard=True, name=name)
    monkeypatch.setitem(sys.modules, "evdev", _make_fake_evdev(registry, {}))
    listener = evdev.EvdevHotkey(rescan_secs=0.02 if unplug is not None else 0,
                                 input_dir=tmp_path)
    listener.start("ctrl+alt+v", lambda: None)
    try:
        t0 = time.monotonic()
        if unplug is not None:
            assert listener._injectors
            (tmp_path / f"event{unplug}").unlink()
            while listener._injectors and time.monotonic() - t0 < 5:
                time.sleep(0.01)
        registry[str(node)].push(*(events or [_FakeEvent(A, 1), _FakeEvent(A, 0)]))
        while not until() and time.monotonic() - t0 < 5:
            time.sleep(0.01)
    finally:
        listener.stop()


def test_the_listener_notes_the_time_and_nothing_else(monkeypatch, tmp_path, caplog):
    t0 = time.monotonic()
    with caplog.at_level("DEBUG"):
        _listen(monkeypatch, tmp_path, ["Keyboard"], lambda: activity.typed_since(t0))
    assert activity.typed_since(t0)
    assert list(activity._seen)[0][0].endswith("event0") and len(activity._seen[0]) == 4
    assert [r.getMessage() for r in caplog.records if ".hotkeys." in r.name] == [
        "Evdev hotkey listener started on 1 keyboards"]


@pytest.mark.parametrize("keyboards, counts", [
    (["keyd virtual keyboard"], True),
    # ydotool's own keys may come back through the remapper.
    (["ydotoold virtual device", "Keyboard", "keyd virtual keyboard"], False),
    (["ydotoold virtual device", "keyd virtual keyboard", "Keyboard"], True),
])
def test_voiceios_own_keys_through_a_remapper_do_not_count(monkeypatch, tmp_path, keyboards, counts):
    read = []
    feed = _Combo.feed
    monkeypatch.setattr(_Combo, "feed", lambda self, code, value, *a: (read.append(value), feed(self, code, value, *a))[1])
    t0 = time.monotonic()
    _listen(monkeypatch, tmp_path, keyboards, lambda: 0 in read)
    assert bool(activity.typed_since(t0)) is counts


def test_a_remapper_counts_again_once_the_injector_is_gone(monkeypatch, tmp_path):
    t0 = time.monotonic()
    _listen(monkeypatch, tmp_path, ["ydotoold virtual device", "keyd virtual keyboard"],
            lambda: activity.typed_since(t0), unplug=0)
    assert activity.typed_since(t0)


def test_two_keys_of_one_report_both_count(monkeypatch, tmp_path):
    mute, left = _FakeEvent(VOLUME, 1), _FakeEvent(LEFT, 1)
    left.sec, left.usec = mute.sec, mute.usec
    t0 = time.monotonic()
    _listen(monkeypatch, tmp_path, ["Keyboard"], lambda: activity.typed_since(t0), events=[mute, left])
    assert activity.typed_since(t0)
