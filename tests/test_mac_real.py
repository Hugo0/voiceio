"""macOS only: what pynput, Quartz and the layout really answer, as far as that
needs no permission and nobody at the keyboard. The rest of the Mac tests use
stand-ins; these check that the stand-ins tell the truth.

On a developer's Mac nothing is typed: key events are made and read in this
process. Only on CI, whose Macs let every program listen, are keys pressed.
What macOS answers where no answer is wrong is printed as a warning, so it can
be read in the CI log."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import warnings

import pytest

if sys.platform != "darwin":
    pytest.skip("needs macOS", allow_module_level=True)

import Quartz

from voiceio import macos_launcher
from voiceio.hotkeys import pynput_backend
from voiceio.typers import macos_keys

CONTROL, OPTION, COMMAND = (Quartz.kCGEventFlagMaskControl, Quartz.kCGEventFlagMaskAlternate,
                            Quartz.kCGEventFlagMaskCommand)
_KEY_V, _KEY_B = 9, 11
_MODIFIER_KEYS = {CONTROL: 59, OPTION: 58, COMMAND: 55}


def _event(keycode: int, flags: int, down: bool = True):
    event = Quartz.CGEventCreateKeyboardEvent(None, keycode, down)
    Quartz.CGEventSetFlags(event, flags)
    return event


def _string(event) -> str:
    length, chars = Quartz.CGEventKeyboardGetUnicodeString(event, 100, None, None)
    return chars if length else ""


@pytest.fixture
def shortcut(monkeypatch):
    """A real PynputHotkey and pynput listener that are never started; press()
    hands the listener real events, as its event tap would."""
    finished = threading.Thread(target=lambda: None)
    finished.start()
    monkeypatch.setattr(pynput_backend, "_start_one_at_a_time", lambda listener: finished)
    monkeypatch.setattr(pynput_backend.PynputHotkey, "_report_key", lambda *a: None)
    made = []

    def start(combo: str):
        fired = threading.Event()
        hotkey = pynput_backend.PynputHotkey()
        hotkey.start(combo, fired.set)
        made.append(hotkey)

        def press(keycode: int, *modifiers: int) -> bool:
            fired.clear()
            held = 0
            for flag in modifiers:
                held |= flag
                hotkey._listener._handle_message(
                    None, Quartz.kCGEventFlagsChanged, _event(_MODIFIER_KEYS[flag], held), None, False)
            hotkey._listener._handle_message(None, Quartz.kCGEventKeyDown, _event(keycode, held), None, False)
            return fired.wait(0.5)
        return press
    yield start
    for hotkey in made:
        hotkey.stop()


@pytest.mark.parametrize("combo, modifiers", [
    ("ctrl+alt+v", (CONTROL, OPTION)), ("alt+v", (OPTION,)), ("super+v", (COMMAND,))])
def test_a_shortcut_fires_on_the_event_macos_makes(shortcut, combo, modifiers):
    flags = sum(modifiers)
    warnings.warn(f"macOS reports {_string(_event(_KEY_V, flags))!r} for {combo}", stacklevel=1)
    assert shortcut(combo)(_KEY_V, *modifiers)


def test_another_key_or_modifier_does_not_fire_it(shortcut):
    assert not shortcut("ctrl+alt+v")(_KEY_B, CONTROL, OPTION)
    assert not shortcut("ctrl+alt+v")(_KEY_V, OPTION)


def test_the_layout_is_read_as_the_stand_ins_have_it():
    codes = macos_keys._key_codes()
    if (codes.get("q"), codes.get("z")) != (12, 6):
        pytest.skip("not a QWERTY layout")
    assert macos_keys.key_code("v") == macos_keys._command_v_key() == _KEY_V


def test_typed_text_is_in_the_events_whatever_the_key(monkeypatch):
    posted = []
    monkeypatch.setattr(Quartz, "CGEventPost", lambda tap, event: posted.append(event))
    macos_keys.type_text("zé√😀")
    assert [_string(event) for event in posted[::2]] == ["z", "é", "√", "😀"]
    assert len(posted) == 8
    assert not any(Quartz.CGEventGetFlags(event) & (CONTROL | OPTION | COMMAND) for event in posted)
    # A key code of another layout: the character wins.
    event = _event(_KEY_V, 0)
    Quartz.CGEventKeyboardSetUnicodeString(event, 1, "z")
    assert _string(event) == "z"


def test_pynput_still_makes_its_tap_where_voiceio_looks():
    from pynput import keyboard
    assert callable(keyboard.Listener._create_event_tap)


def test_every_symbol_voiceio_uses_exists():
    for name in ("CGEventTapIsEnabled", "CGEventKeyboardSetUnicodeString", "CGSessionCopyCurrentDictionary"):
        assert callable(getattr(Quartz, name))
    # What _request() calls. Not run here: macOS would ask.
    from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
    assert callable(AXIsProcessTrustedWithOptions) and kAXTrustedCheckOptionPrompt
    assert macos_launcher._framework("CoreGraphics").CGRequestListenEventAccess


def test_the_permissions_can_be_read(capsys):
    macos_launcher._print_preflight()
    answer = json.loads(capsys.readouterr().out)
    warnings.warn(f"permissions here: {answer}", stacklevel=1)
    assert isinstance(answer["accessibility"], bool) and isinstance(answer["input_monitoring"], bool)
    assert answer["microphone"] in (0, 1, 2, 3)


def test_a_protected_keyboard_is_noticed():
    carbon = macos_launcher._framework("Carbon")
    carbon.EnableSecureEventInput()
    try:
        program = macos_keys.keyboard_taken_by()
    finally:
        carbon.DisableSecureEventInput()
    warnings.warn(f"the keyboard is protected by {program!r}", stacklevel=1)
    assert program is not None


@pytest.fixture
def keyboard():
    """The machine's own keyboard events, where macOS lets this process listen."""
    if not (macos_launcher._framework("CoreGraphics").CGPreflightListenEventAccess() & 0xFF
            and pynput_backend._check_macos_accessibility()):
        pytest.skip("macOS doesn't let this process listen to the keyboard")


@pytest.fixture
def keys(keyboard):
    """press(key code, flags, down) presses a key of this Mac, as a keyboard does."""
    if not os.environ.get("CI"):
        pytest.skip("presses keys: not on somebody's own Mac")
    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)

    def press(keycode: int, flags: int, down: bool) -> None:
        event = Quartz.CGEventCreateKeyboardEvent(source, keycode, down)
        Quartz.CGEventSetFlags(event, flags)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
        time.sleep(0.05)
    return press


@pytest.fixture
def heard(keyboard):
    """What apps get: the characters of every key press, as they pass by."""
    from pynput import keyboard as pk
    chars: list[str] = []

    class Tap(pk.Listener):
        def _handle_message(self, proxy, kind, event, refcon, injected):
            if kind == Quartz.kCGEventKeyDown:
                chars.append(_string(event))

    tap = Tap()
    tap.start()
    tap.wait()
    yield chars
    tap.stop()
    tap.join(3)


def test_the_default_shortcut_fires_when_its_keys_are_pressed(keys, heard):
    pressed, released = threading.Event(), threading.Event()
    hotkey = pynput_backend.PynputHotkey()
    hotkey.start("ctrl+alt+v", pressed.set, released.set)
    try:
        keys(59, CONTROL, True)
        keys(58, CONTROL | OPTION, True)
        keys(_KEY_V, CONTROL | OPTION, True)
        got = pressed.wait(2)
        keys(_KEY_V, CONTROL | OPTION, False)
        keys(58, CONTROL, False)
        keys(59, 0, False)
        warnings.warn(f"a pressed Control+Option+V arrives as {heard}", stacklevel=1)
        assert got and released.wait(2)
    finally:
        hotkey.stop()


def test_voiceios_typing_does_not_let_go_of_the_held_shortcut(keys, heard):
    released = threading.Event()
    hotkey = pynput_backend.PynputHotkey()
    hotkey.start("ctrl+alt+v", lambda: None, released.set)
    try:
        for keycode, flags in ((59, CONTROL), (58, CONTROL | OPTION), (_KEY_V, CONTROL | OPTION)):
            keys(keycode, flags, True)
        macos_keys.type_text("vV")
        time.sleep(0.5)
        assert "".join(heard).endswith("vV") and not released.is_set()
        for keycode, flags in ((_KEY_V, CONTROL | OPTION), (58, CONTROL), (59, 0)):
            keys(keycode, flags, False)
        assert released.wait(2)
    finally:
        hotkey.stop()


def _pick_layout(name: str) -> str:
    """Switch this Mac to a keyboard layout; the one it had."""
    import objc
    from Foundation import NSBundle
    carbon, tis = NSBundle.bundleWithPath_("/System/Library/Frameworks/Carbon.framework"), {}
    objc.loadBundleFunctions(carbon, tis, [
        ("TISCopyCurrentKeyboardInputSource", b"@"), ("TISGetInputSourceProperty", b"@@@"),
        ("TISCreateInputSourceList", b"@@Z"), ("TISEnableInputSource", b"i@"), ("TISSelectInputSource", b"i@")])
    objc.loadBundleVariables(carbon, tis, [("kTISPropertyInputSourceID", b"@")])
    by_name = tis["kTISPropertyInputSourceID"]
    before = tis["TISGetInputSourceProperty"](tis["TISCopyCurrentKeyboardInputSource"](), by_name)
    source = tis["TISCreateInputSourceList"]({by_name: name}, True)[0]
    assert tis["TISEnableInputSource"](source) == 0 and tis["TISSelectInputSource"](source) == 0
    time.sleep(1)
    return before


def test_typed_text_arrives_after_a_switch_of_the_layout(keys, heard):
    text = "hello zebra yes é√"
    macos_keys.type_text(text)
    time.sleep(0.5)
    before = _pick_layout("com.apple.keylayout.German")
    try:
        codes = macos_keys._key_codes()
        macos_keys.type_text(text)
        time.sleep(0.5)
    finally:
        _pick_layout(before)
    assert (codes["z"], codes["y"]) == (16, 6), "not the German layout"
    assert "".join(heard) == text * 2


def test_the_shortcut_moves_with_the_layout(keys):
    hotkey = pynput_backend.PynputHotkey()
    hotkey.start("ctrl+alt+z", lambda: None)
    before = None
    try:
        assert hotkey._combo[0] == 6 and not hotkey.key_moved()
        before = _pick_layout("com.apple.keylayout.German")
        pynput_backend.restart_dead_listeners()
        assert hotkey._combo[0] == 16 and hotkey.is_listening()
    finally:
        hotkey.stop()
        if before:
            _pick_layout(before)


def test_nobody_is_away_from_this_mac():
    from voiceio import presence
    session = presence._quartz_session() or {}
    warnings.warn(f"the session: {sorted(map(str, session))}, on console: "
                  f"{session.get('kCGSSessionOnConsoleKey')}", stacklevel=1)
    assert not presence.MacSessionProbe().screen_locked()
    assert session.get("kCGSSessionOnConsoleKey", True)


def test_a_tap_that_was_switched_off_is_started_again(keyboard):
    hotkey = pynput_backend.PynputHotkey()
    hotkey.start("ctrl+alt+v", lambda: None)
    try:
        assert hotkey.is_listening()
        first = hotkey._listener
        Quartz.CGEventTapEnable(first.tap, False)
        assert not hotkey.is_listening()
        pynput_backend.restart_dead_listeners()
        assert hotkey._listener is not first and hotkey.is_listening()
    finally:
        hotkey.stop()
