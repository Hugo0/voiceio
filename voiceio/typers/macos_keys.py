"""Synthesize key events on macOS with Quartz, so no System Events process.

Needs only the Accessibility permission voiceio already has for hotkeys;
driving System Events through osascript also needs Automation. Quartz is
imported inside the functions: it exists only on macOS.
"""
from __future__ import annotations

_KEY_V = 9
_KEY_BACKSPACE = 51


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


def paste() -> None:
    _tap(_KEY_V, command=True)


def backspace(n: int) -> None:
    _tap(_KEY_BACKSPACE, command=False, count=n)
