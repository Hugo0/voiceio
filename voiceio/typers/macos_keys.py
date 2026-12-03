"""Synthesize key events on macOS with Quartz, so no System Events process.

Needs only the Accessibility permission voiceio already has for hotkeys;
driving System Events through osascript also needs Automation. Quartz and
pynput are imported inside the functions: they exist only on macOS.
"""
from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_KEY_V = 9               # V on ANSI QWERTY
_KEY_BACKSPACE = 51      # the same key on every layout
_COMMAND = 1             # cmdKey >> 8, the Command modifier as UCKeyTranslate takes it
_LAYOUT_WAIT_SECS = 1.0


def _tap(keycode: int, command: bool, count: int = 1) -> None:
    """Press and release ``keycode`` ``count`` times. The flags are set
    explicitly: a modifier physically held (the hold-to-talk Option key) would
    otherwise turn Cmd+V into Opt+Cmd+V and Backspace into delete-word."""
    import Quartz

    source = Quartz.CGEventSourceCreate(Quartz.kCGEventSourceStateHIDSystemState)
    flags = Quartz.kCGEventFlagMaskCommand if command else 0
    for _ in range(count):
        for down in (True, False):
            event = Quartz.CGEventCreateKeyboardEvent(source, keycode, down)
            Quartz.CGEventSetFlags(event, flags)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def _command_v_key() -> int:
    """The key that types v with Command held on the active input source.

    A key code is a key position: on Dvorak, Cmd+V is the key QWERTY calls
    period; on "Dvorak - QWERTY ⌘" and Cyrillic layouts it is the QWERTY V.
    The layout is read per paste, so a switch of input source applies at once.
    Reading it is a TIS call, which must not overlap a pynput listener start;
    if one holds TIS_LOCK too long, the QWERTY V is the best guess.
    """
    # pynput's own layout reader: the same TIS calls its listener makes.
    from pynput._util.darwin import keycode_context, keycode_to_string

    from voiceio.hotkeys.pynput_backend import TIS_LOCK

    if not TIS_LOCK.acquire(timeout=_LAYOUT_WAIT_SECS):
        log.warning("Keyboard layout busy, pasting with the QWERTY V key")
        return _KEY_V
    try:
        with keycode_context() as layout:
            for keycode in range(128):
                if keycode_to_string(layout, keycode, _COMMAND) == "v":
                    return keycode
    finally:
        TIS_LOCK.release()
    return _KEY_V


def paste() -> None:
    _tap(_command_v_key(), command=True)


def backspace(n: int) -> None:
    _tap(_KEY_BACKSPACE, command=False, count=n)
