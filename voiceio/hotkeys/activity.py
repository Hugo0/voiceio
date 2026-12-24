"""When the user last pressed a key that may have changed the text or moved
the cursor. Only the time is kept, never which key, and it is never logged.

A keystroke typer corrects by pressing BackSpace, counting on its own words
being right before the cursor. A key of the user's in between makes that wrong,
in the same window too: a letter, an arrow, a switch to another terminal pane.
Only the evdev listener (Wayland) reports keys here: on X11 and macOS a
listener also sees the keys voiceio types itself. Clicks aren't seen at all:
voiceio may only read keyboards.
"""
from __future__ import annotations

import threading
import time

_NEVER = float("-inf")
# A shortcut of the desktop's that runs `voiceio toggle` reaches us as a key
# first and as a command right after.
_COMMAND_SECS = 0.7
# Two listeners stamp one key press this close together. Short, so that fast
# typing before a shortcut is not taken for the shortcut.
_SAME_KEY_SECS = 0.02

_lock = threading.Lock()
_last = _before = _NEVER


def note_key(at: float) -> None:
    """The user pressed an editing key at `at` (time.monotonic)."""
    global _last, _before
    with _lock:
        if at > _last + _SAME_KEY_SECS:     # not another listener's view of the same key
            _before = _last
        _last = max(_last, at)


def was_command() -> None:
    """A command arrived: the key just pressed was its shortcut, not typing."""
    global _last
    with _lock:
        if time.monotonic() - _last < _COMMAND_SECS:
            _last = _before


def key_since(t: float) -> bool:
    """Whether the user pressed an editing key after `t`."""
    return _last > t
