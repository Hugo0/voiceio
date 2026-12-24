"""When the user last pressed a key that may have changed the text or moved
the cursor. Only times are kept, never which key, and nothing is logged.

A keystroke typer corrects by pressing BackSpace, counting on its own words
being right before the cursor. A key of the user's in between makes that wrong,
in the same window too: a letter, an arrow, a switch to another terminal pane.
The evdev listener (Wayland), pynput's (macOS) and x11_keys.py report keys here,
never the ones voiceio types itself. Clicks are seen on X11 only: elsewhere
voiceio only reads keyboards.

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
_MENU_SECS = 10.0       # and a menu between its click and the one in it

_lock = threading.Lock()
_typed = _NEVER     # the last key that edits
_chord = _NEVER     # a chord still undecided
# Mouse buttons, undecided as long: (when, whether near the edge of the screen).
_clicks: collections.deque = collections.deque(maxlen=8)
# Presses already seen (keyboard, time, place in its report): each hotkey has its own listener.
_seen: collections.deque = collections.deque(maxlen=32)


def _settle() -> None:
    """What was undecided was no command."""
    global _typed, _chord
    _typed, _chord = max(_typed, _chord, *(at for at, _ in _clicks)), _NEVER
    _clicks.clear()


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


def note_click(at: float, *, edge: bool = False) -> None:
    """The user pressed a mouse button; `edge`: where a panel may be."""
    global _typed, _chord
    with _lock:
        _typed, _chord = max(_typed, _chord), _NEVER
        if len(_clicks) == _clicks.maxlen:
            _typed = max(_typed, _clicks[0][0])
        _clicks.append((at, edge))


def _forget_click() -> None:
    """The last click ran a command; the one before may have opened its menu."""
    if _clicks and time.monotonic() - _clicks[-1][0] < COMMAND_SECS:
        at, _ = _clicks.pop()
        if _clicks and _clicks[-1][1] and at - _clicks[-1][0] < _MENU_SECS:
            _clicks.pop()


def was_command() -> None:
    """A command arrived: the chord or click just before was what ran it."""
    global _chord
    with _lock:
        if time.monotonic() - _chord < COMMAND_SECS:
            _chord = _NEVER
        _forget_click()


def was_tray() -> None:
    """The tray was used: that click was not one into the text. A chord before
    it still counts, where clicks can't be seen."""
    with _lock:
        _forget_click()


def typed_since(t: float) -> bool | None:
    """Whether the user pressed an editing key after `t`, or clicked. None
    while a chord or click is undecided."""
    with _lock:
        if _chord > t and time.monotonic() - _chord >= COMMAND_SECS:
            _settle()
        clicks = [at for at, _ in _clicks if at > t]
        if _typed > t or clicks and time.monotonic() - clicks[0] >= COMMAND_SECS:
            return True
        return None if _chord > t or clicks else False
