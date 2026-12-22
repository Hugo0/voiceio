"""The paste keystroke: which chord, and pressing it with ydotool, wtype or xdotool.

Shared by the clipboard typer and the IBus typer's no-focus fallback.
"""
from __future__ import annotations

import logging
import subprocess
import threading
import time

log = logging.getLogger(__name__)

# name: (evdev code for ydotool, wtype name, xdotool name)
_MODIFIERS = {
    "ctrl": (29, "ctrl", "ctrl"),
    "shift": (42, "shift", "shift"),
    "alt": (56, "alt", "alt"),
    "super": (125, "logo", "super"),
}
_KEYS = {
    "v": (47, "v", "v"),
    "insert": (110, "Insert", "Insert"),
}
DEFAULT = (["ctrl"], "v")
# Every wtype call creates a new virtual keyboard and uploads its keymap. Its
# first key event can reach the focused app before that keymap does and is
# dropped (19 of 20 back-to-back calls lost their first character in foot on
# sway, packaging/ci/typing_e2e.py): text loses a letter, a paste chord loses
# its ctrl, BackSpace runs delete one too few. A short sleep first fixes it.
WTYPE_SETTLE = ("-s", "20")
# One focus query per dictation, not per streamed word.
_FOCUS_TTL = 1.0
_focus_lock = threading.Lock()
_focus_cache: tuple[float, bool] = (float("-inf"), False)


def parse_paste_keys(spec: str) -> tuple[list[str], str]:
    """``"ctrl+shift+v"`` → (["ctrl", "shift"], "v"); ctrl+v if not understood.

    A chord needs at least one modifier: a bare ``v`` would type a literal
    v into the focused app on every paste, and a bare ``insert`` toggles
    overwrite mode; neither pastes.
    """
    *mods, key = [part.strip().lower() for part in spec.split("+")]
    if key in _KEYS and mods and len(set(mods)) == len(mods) \
            and all(m in _MODIFIERS for m in mods):
        return mods, key
    log.warning("output.paste_keys %r not understood (needs a modifier: %s; "
                "keys: %s), using ctrl+v", spec, ", ".join(_MODIFIERS), ", ".join(_KEYS))
    return list(DEFAULT[0]), DEFAULT[1]


def paste_command(tool: str, mods: list[str], key: str) -> list[str]:
    """argv that presses mods+key with ydotool, wtype or xdotool."""
    if tool == "ydotool":
        codes = [_MODIFIERS[m][0] for m in mods]
        k = _KEYS[key][0]
        return ["ydotool", "key", *(f"{c}:1" for c in codes), f"{k}:1", f"{k}:0",
                *(f"{c}:0" for c in reversed(codes))]
    if tool == "wtype":
        names = [_MODIFIERS[m][1] for m in mods]
        return ["wtype", *WTYPE_SETTLE, *(a for n in names for a in ("-M", n)), "-k", _KEYS[key][1],
                *(a for n in reversed(names) for a in ("-m", n))]
    combo = [_MODIFIERS[m][2] for m in mods] + [_KEYS[key][2]]
    return ["xdotool", "key", "--clearmodifiers", "+".join(combo)]


def backspace_command(tool: str, n: int, *, ydotool_v1: bool = True) -> list[str]:
    """argv that presses BackSpace ``n`` times in one batched call."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if tool == "xdotool":
        return ["xdotool", "key", "--clearmodifiers", "--delay", "12"] + ["BackSpace"] * n
    if tool == "ydotool":
        if ydotool_v1:
            keys: list[str] = []
            for _ in range(n):
                keys.extend(["14:1", "14:0"])
            return ["ydotool", "key", *keys]
        return ["ydotool", "key", "--key-delay", "2", *(["Backspace"] * n)]
    if tool == "wtype":
        args: list[str] = []
        for _ in range(n):
            args.extend(["-k", "BackSpace"])
        return ["wtype", *WTYPE_SETTLE, *args]
    raise ValueError(f"Unknown backspace tool: {tool!r}")


def _terminal_focused() -> bool:
    global _focus_cache
    from voiceio import focus
    with _focus_lock:
        at, terminal = _focus_cache
        now = time.monotonic()
        if now - at > _FOCUS_TTL:
            window = focus.focused_window()
            terminal = focus.is_terminal(window)
            _focus_cache = (now, terminal)
            if terminal:
                log.debug("Focused window is a terminal (%s)", window.app_id)
        return terminal


class PasteKeys:
    """The configured chord, switched to ``terminal_keys`` while a terminal
    has focus — only when the configured chord is the default ctrl+v and the
    compositor can tell (Hyprland, sway, niri, X11)."""

    def __init__(self, keys: str = "ctrl+v", terminal_keys: str = ""):
        self.mods, self.key = parse_paste_keys(keys)
        self._terminal = (parse_paste_keys(terminal_keys)
                          if terminal_keys.strip() and (self.mods, self.key) == DEFAULT
                          else None)

    def for_focus(self) -> tuple[list[str], str]:
        if self._terminal is not None and _terminal_focused():
            return self._terminal
        return self.mods, self.key


def release_command(tool: str, mods: list[str], key: str) -> list[str] | None:
    """argv that releases a chord a failed press may have left down: the key
    first, then the modifiers in reverse order (the order a completed press
    releases them). None where nothing can stay down.

    ydotool's keys are ydotoold's uinput keyboard and xdotool's the X
    server's XTEST keyboard: both outlive the helper, so a helper killed
    between a key-down and its key-up leaves that key held for every app.
    wtype's virtual keyboard dies with the wtype process, and the compositor
    releases its keys then.
    """
    if tool == "ydotool":
        return ["ydotool", "key", f"{_KEYS[key][0]}:0",
                *(f"{_MODIFIERS[m][0]}:0" for m in reversed(mods))]
    if tool == "xdotool":
        return ["xdotool", "keyup", _KEYS[key][2],
                *(_MODIFIERS[m][2] for m in reversed(mods))]
    return None


def release_keys(tool: str, mods: list[str], key: str) -> bool:
    """Force-release what a half-executed paste may have left down.

    `ydotool key 29:1 47:1 47:0 29:0` emits each press and release as a
    separate uinput event. Dying after `47:1` (timeout, ydotoold gone)
    leaves V held BELOW the compositor, which then auto-repeats it into the
    focused app (vvvvvvv), and Ctrl held for every keystroke after. The key
    goes up first, so a still-held modifier never meets a fresh V repeat.
    Releasing an already-released key is a no-op, so this is always safe.
    Returns whether the release went through.
    """
    cmd = release_command(tool, mods, key)
    if cmd is None:
        return True
    try:
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0:
        log.debug("Released the paste keys after a failed %s paste", tool)
        return True
    log.warning("Could not release the paste keys after a failed %s paste — "
                "if a key seems stuck or repeats, tap it (and Ctrl) once", tool)
    return False


def press(tool: str, mods: list[str], key: str) -> None:
    """Press the chord. Raises CalledProcessError/TimeoutExpired/OSError."""
    try:
        subprocess.run(paste_command(tool, mods, key), check=True,
                       capture_output=True, timeout=3)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        # A non-zero exit or a kill can come after any key-down went out.
        release_keys(tool, mods, key)
        raise
