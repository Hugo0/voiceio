"""When the user last pressed a key that may have changed the text or moved
the cursor. Only times are kept, never which key, and nothing is logged.

A keystroke typer corrects by pressing BackSpace, counting on its own words
being right before the cursor. A key of the user's in between makes that wrong,
in the same window too: a letter, an arrow, a switch to another terminal pane.
The evdev listener (Wayland) and pynput's on macOS report keys here; on X11 a
listener can't tell them from the keys voiceio types itself. Clicks aren't seen
at all: voiceio only reads keyboards.

A chord or F key (Alt+D, Super+V, F9) may be a shortcut of the desktop's that runs
`voiceio toggle`. It stays undecided for a moment: nothing is deleted then,
and if the command arrives the chord is forgotten, otherwise it was editing.
"""
from __future__ import annotations

import collections
import threading
import time

_NEVER = float("-inf")
# How long a command may take from its shortcut to us (`voiceio toggle` starts
# in 0.1 s, on a busy machine in a second).
COMMAND_SECS = 2.0

_lock = threading.Lock()
_typed = _NEVER     # the last key that edits
_chord = _NEVER     # a chord still undecided
# Presses already seen (keyboard, time, place in its report): each hotkey has its own listener.
_seen: collections.deque = collections.deque(maxlen=32)


def _settle() -> None:
    """The undecided chord was no command's shortcut."""
    global _typed, _chord
    _typed, _chord = max(_typed, _chord), _NEVER


def note_key(at: float, press: object, *, chord: bool = False) -> None:
    """The user pressed an editing key at `at` (time.monotonic). `press`
    names the event, the same for every listener that reads it."""
    global _typed, _chord
    with _lock:
        if press in _seen:
            return
        _seen.append(press)
        _settle()
        if chord:
            _chord = at
        else:
            _typed = max(_typed, at)


def note_other(press: object) -> None:
    """A key that edits nothing (mute) or a hotkey of voiceio's: if a command
    follows, this was its shortcut and not the chord before it."""
    with _lock:
        if press not in _seen:
            _seen.append(press)
            _settle()


def was_command() -> None:
    """A command arrived: the chord just pressed was its shortcut."""
    global _chord
    with _lock:
        if time.monotonic() - _chord < COMMAND_SECS:
            _chord = _NEVER


def typed_since(t: float) -> bool | None:
    """Whether the user pressed an editing key after `t`. None while a chord
    is undecided."""
    with _lock:
        if _chord > t and time.monotonic() - _chord >= COMMAND_SECS:
            _settle()
        if _typed > t:
            return True
        return None if _chord > t else False
