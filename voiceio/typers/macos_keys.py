"""Synthesize key events on macOS with Quartz, so no System Events process.

Needs only the Accessibility permission voiceio already has for hotkeys;
driving System Events through osascript also needs Automation. Quartz and
pynput are imported inside the functions: they exist only on macOS.
"""
from __future__ import annotations

import logging
from collections.abc import Iterable

log = logging.getLogger(__name__)

_KEY_V = 9               # V on ANSI QWERTY
_KEY_BACKSPACE = 51      # the same key on every layout
_CONTROL_KEYS = {"\n": 36, "\r": 36, "\t": 48}     # Return and Tab
_COMMAND = 1             # cmdKey >> 8, the Command modifier as UCKeyTranslate takes it
_LAYOUT_WAIT_SECS = 1.0
_KEYPAD = range(65, 93)
OURS = 0x766F696F        # marks voiceio's own key events, for its listeners


def _tap(keys: Iterable[tuple[int, str]], command: bool = False) -> None:
    """Press and release keys in turn: a key code and the character it is to
    type, "" for whatever the key does. The flags are set
    explicitly: a modifier physically held (the hold-to-talk Option key) would
    otherwise turn Cmd+V into Opt+Cmd+V and Backspace into delete-word."""
    import Quartz

    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    flags = Quartz.kCGEventFlagMaskCommand if command else 0
    for keycode, char in keys:
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(source, keycode, down)
            Quartz.CGEventSetFlags(event, flags)
            Quartz.CGEventSetIntegerValueField(event, Quartz.kCGEventSourceUserData, OURS)
            if char:    # its length counts UTF-16 units: two for an emoji
                Quartz.CGEventKeyboardSetUnicodeString(
                    event, len(char.encode("utf-16-le")) // 2, char)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def _key_codes(modifiers: int = 0) -> dict[str, int]:
    """{character: key code} on the active input source, while ``modifiers``
    (as UCKeyTranslate takes them) are held.

    Read per use, so a switch of input source applies at once. Reading it is
    a TIS call, which must not overlap a pynput listener start; {} when one
    holds TIS_LOCK too long.
    """
    # pynput's own layout reader: the same TIS calls its listener makes.
    from pynput._util.darwin import keycode_context, keycode_to_string

    from voiceio.hotkeys.pynput_backend import TIS_LOCK

    if not TIS_LOCK.acquire(timeout=_LAYOUT_WAIT_SECS):
        log.warning("Keyboard layout busy, assuming a US one")
        return {}
    try:
        with keycode_context() as layout:
            codes: dict[str, int] = {}
            for keycode in range(128):
                codes.setdefault(keycode_to_string(layout, keycode, modifiers), keycode)
    finally:
        TIS_LOCK.release()
    return codes


def _command_v_key() -> int:
    """The key that types v with Command held. A key code is a key position:
    on Dvorak, Cmd+V is the key QWERTY calls period; on "Dvorak - QWERTY ⌘"
    and Cyrillic layouts it is the QWERTY V."""
    return _key_codes(_COMMAND).get("v", _KEY_V)


def key_code(char: str, *, guess: bool = True) -> int | None:
    """The key labelled ``char``: the one that types it, or types it with
    Command held (Latin letters on a Cyrillic layout), else the one a US
    keyboard has it on (the digits of a French one, which has them plain only
    on the keypad) unless `guess` is off. None: no such key."""
    from pynput._util.darwin_vks import SYMBOLS

    for modifiers in (0, _COMMAND):
        if (code := _key_codes(modifiers).get(char)) is not None and code not in _KEYPAD:
            return code
    if not guess:
        return None
    return next((code for code, symbol in SYMBOLS.items() if symbol == char), None)


def keyboard_taken_by() -> str | None:
    """While a password field or Terminal's Secure Keyboard Entry has the
    keyboard, macOS sends no listener any key. The program behind it, "" when
    macOS doesn't say; None while the keyboard is free."""
    import ctypes

    import Quartz
    carbon = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/Carbon.framework/Carbon")
    carbon.IsSecureEventInputEnabled.restype = ctypes.c_bool
    if not carbon.IsSecureEventInputEnabled():
        return None
    session = Quartz.CGSessionCopyCurrentDictionary() or {}
    name = ctypes.create_string_buffer(256)
    ctypes.CDLL(None).proc_name(int(session.get("kCGSSessionSecureInputPID", 0)), name, len(name))
    return name.value.decode(errors="replace")


def paste() -> None:
    _tap([(_command_v_key(), "")], command=True)


def backspace(n: int) -> None:
    _tap([(_KEY_BACKSPACE, "")] * n)


def type_text(text: str) -> None:
    """Every event carries its character, so a layout picked in between can't
    turn it into another one. Its key code is right too where the layout has
    the character on a plain key: some apps (virtual machines) go by that."""
    codes = _key_codes()
    _tap((_CONTROL_KEYS[char], "") if char in _CONTROL_KEYS else (codes.get(char, 0), char)
         for char in text)
