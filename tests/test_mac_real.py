"""macOS only: what pynput, Quartz and the layout really answer, as far as that
needs no permission and nobody at the keyboard. The rest of the Mac tests use
stand-ins; these check that the stand-ins tell the truth.

Nothing is typed: key events are made and read in this process, never posted.
What macOS answers where no answer is wrong is printed as a warning, so it can
be read in the CI log."""
from __future__ import annotations

import json
import sys
import threading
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


def test_a_tap_that_was_switched_off_is_started_again():
    """The real thing, where macOS lets this process listen to the keyboard."""
    if not (macos_launcher._framework("CoreGraphics").CGPreflightListenEventAccess() & 0xFF
            and pynput_backend._check_macos_accessibility()):
        pytest.skip("macOS doesn't let this process listen to the keyboard")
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
