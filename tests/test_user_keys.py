"""A key of the user's during a dictation ends corrections: their BackSpaces
count on voiceio's own words being right before the cursor."""
from __future__ import annotations

import time

import pytest

from voiceio.display import TypedText
from voiceio.hotkeys import activity, evdev
from voiceio.hotkeys.evdev import _Combo
from voiceio.hotkeys.socket_backend import SocketHotkey

A, V, TAB, ENTER, LEFT, ESC = 30, 47, 15, 28, 105, 1
CTRL, ALT, SUPER, SHIFT = 29, 56, 125, 42
F9, CAPS, VOLUME = 67, 58, 114


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(activity, "_last", float("-inf"))
    monkeypatch.setattr(activity, "_before", float("-inf"))
    monkeypatch.setattr(_Combo, "_all", set())
    monkeypatch.setattr("voiceio.display.DELETE_SETTLE_SECS", 0)


def _press(combo, *codes):
    """Press the keys down in turn on one keyboard, then let go; whether the
    last one counted as typing."""
    for code in codes:
        combo.feed(code, 1, time.monotonic(), "kbd")
        typing = combo.is_typing(code, 1, "kbd")
    for code in codes:
        combo.feed(code, 0, time.monotonic(), "kbd")
        assert not combo.is_typing(code, 0, "kbd")
    return typing


@pytest.mark.parametrize("codes, typing", [
    ((A,), True), ((SHIFT, A), True), ((ENTER,), True), ((LEFT,), True), ((TAB,), True),
    ((CTRL, A), True), ((ALT, LEFT), True),
    ((SHIFT,), False), ((CTRL,), False), ((SUPER,), False), ((CAPS,), False),
    ((F9,), False), ((VOLUME,), False),
    ((SUPER, V), False), ((CTRL, ALT, A), False),
])
def test_only_keys_that_edit_count(codes, typing):
    assert _press(_Combo(V, [{CTRL}, {SHIFT}]), *codes) is typing


def test_no_hotkey_of_voiceios_counts_whichever_listener_sees_it():
    dictate, cancel = _Combo(V, [{CTRL, 97}]), _Combo(ESC, [])
    for listener in (dictate, cancel):
        assert not _press(listener, CTRL, V)
        assert not _press(listener, ESC)
        assert _press(listener, V)          # without its Ctrl it is a letter


class _Field:
    """A text field, the cursor at its end."""
    name = "field"

    def __init__(self):
        self.text = ""

    def type_text(self, text):
        self.text += text

    def delete_chars(self, n):
        self.text = self.text[:-n]


@pytest.mark.parametrize("window", ["A", None])
def test_after_a_key_of_the_users_nothing_is_deleted(window):
    field = _Field()
    display = TypedText(field, focus_probe=lambda: window)
    display.apply("the red fax jumps")
    display.apply("the red fax jumps")
    field.type_text("!")
    activity.note_key(time.monotonic())
    display.apply("the red fox jumps over", final=True)
    assert field.text == "the red fax jumps! over"


def test_a_key_before_the_dictation_does_not_matter():
    field = _Field()
    activity.note_key(time.monotonic())
    display = TypedText(field, focus_probe=lambda: "A")
    display.apply("the red fax jumps")
    display.apply("the red fox jumps", final=True)
    assert field.text == "the red fox jumps"


def test_the_shortcut_that_sends_a_command_is_not_typing():
    # e.g. Alt+D bound in the compositor to `voiceio toggle`: we see the key.
    t0 = time.monotonic()
    activity.note_key(time.monotonic())
    SocketHotkey()._dispatch("no such command")
    assert not activity.key_since(t0)


def test_fast_typing_right_before_the_shortcut_still_counts():
    t0 = time.monotonic()
    for i in range(1, 6):
        activity.note_key(t0 + i * 0.1)
    activity.was_command()
    assert activity.key_since(t0)


def test_the_listener_notes_the_time_and_nothing_else(monkeypatch, tmp_path, caplog):
    import sys

    from test_evdev_hotplug import _FakeDevice, _FakeEvent, _make_fake_evdev
    node = tmp_path / "event0"
    node.write_text("kbd")
    keyboard = _FakeDevice(str(node), is_keyboard=True)
    monkeypatch.setitem(sys.modules, "evdev", _make_fake_evdev({str(node): keyboard}, {}))
    listener = evdev.EvdevHotkey(rescan_secs=0, input_dir=tmp_path)
    t0 = time.monotonic()
    with caplog.at_level("DEBUG"):
        listener.start("ctrl+alt+v", lambda: None)
        try:
            keyboard.push(_FakeEvent(A, 1), _FakeEvent(A, 0))
            while not activity.key_since(t0) and time.monotonic() - t0 < 5:
                time.sleep(0.01)
        finally:
            listener.stop()
    assert activity.key_since(t0)
    assert {k for k, v in vars(activity).items() if isinstance(v, float)} == {
        "_NEVER", "_COMMAND_SECS", "_SAME_KEY_SECS", "_last", "_before"}
    assert [r.getMessage() for r in caplog.records] == [
        "Evdev hotkey listener started on 1 keyboards"]
