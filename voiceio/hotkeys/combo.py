"""How shortcuts are spelled: the config says "ctrl+alt+v", a Mac's keyboard
Control, Option and Command. Pure text, no keyboard library."""
from __future__ import annotations

import sys

_ALIASES = {
    "control": "ctrl", "option": "alt", "opt": "alt",
    "cmd": "super", "command": "super", "win": "super", "meta": "super",
    "return": "enter", "esc": "escape",
    "right option": "alt_r", "right command": "cmd_r", "right control": "ctrl_r",
}
MODIFIERS = ("ctrl", "alt", "shift", "super")
_SIDES = {f"{key}_{side}" for key in ("ctrl", "alt", "shift", "cmd") for side in "lr"}
_KEYS = {*MODIFIERS, *_SIDES, "space", "enter", "tab", "escape", "backspace", "delete",
         "home", "end", "page_up", "page_down", "left", "right", "up", "down", "caps_lock",
         *(f"f{i}" for i in range(1, 21))}
_NOT_ON_A_MAC = {"f21", "f22", "f23", "f24", "pause", "insert", "scroll_lock", "print_screen", "num_lock", "menu"}

_MAC_NAMES = {"ctrl": "Control", "alt": "Option", "super": "Command", "cmd": "Command",
              "enter": "Return"}


def is_mac() -> bool:
    return sys.platform == "darwin"


def normalize(combo: str | int) -> str:
    """The config's spelling: "Cmd + Option + D" is "super+alt+d". An unquoted
    `key = 1` in the config is a number."""
    parts = [" ".join(part.split()) for part in str(combo).lower().split("+")]
    return "+".join(_ALIASES.get(part, part) for part in parts)


def problem(combo: str, *, mac: bool | None = None) -> str:
    """Why a normalized combo can't be the shortcut, for the user; "" if it can."""
    mac = is_mac() if mac is None else mac
    *mods, key = combo.split("+")
    for mod in mods:
        if mod not in MODIFIERS:
            return f"'{mod}' can't be held with another key: use " + (
                "Control, Option, Shift or Command." if mac else "ctrl, alt, shift or super.")
    if len(key) != 1 and key not in _KEYS and (mac or key not in _NOT_ON_A_MAC):
        return f"There is no key called '{key}'." if key else "The key to press is missing at the end."
    if not mac and key in {*MODIFIERS, *_SIDES}:
        return "Hold ctrl, alt, shift or super and press another key, or pick an F key."
    if mac and mods == ["super"] and len(key) == 1:
        return (f"{label(combo, mac=True)} belongs to the app you are in (Command+V is Paste). "
                "Add Control or Option.")
    return ""


def label(combo: str, *, mac: bool | None = None) -> str:
    """The combo as the user's keyboard names it."""
    if not (is_mac() if mac is None else mac):
        return combo

    def name(part: str) -> str:
        base, _, side = part.partition("_")
        if part in _SIDES:
            return f"{'Right' if side == 'r' else 'Left'} {_MAC_NAMES.get(base, base.title())}"
        return _MAC_NAMES.get(part) or part.replace("_", " ").title()

    return "+".join(map(name, normalize(combo).split("+")))


def read_aloud(hotkey: str) -> str:
    """How to have text read out. A Mac has no selection to read, only what was copied."""
    how = "Copy text (Command+C), then press" if is_mac() else "Select text and press"
    return f"{how} {label(hotkey)} to hear it spoken."
