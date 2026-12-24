"""Whether ydotool can type a text: it presses keys by US-QWERTY position.

ydotool 1.x's ``type`` maps each ASCII character to the evdev key at its
US-QWERTY position (plus Shift). Anything outside that table gets a garbage
keycode, and on any other layout the right key position is the wrong
character ("yes" types "zes" on German QWERTZ). Text it cannot type is
pasted instead (typers/ydotool.py).
"""
from __future__ import annotations

import configparser
import functools
import logging
import os
import shutil
import subprocess
from pathlib import Path

log = logging.getLogger(__name__)

_TYPEABLE = frozenset(chr(c) for c in range(0x20, 0x7F)) | {"\t", "\n"}


def ascii_typeable(text: str) -> bool:
    """Every character is in ydotool's table: printable ASCII, Tab, Return."""
    return all(c in _TYPEABLE for c in text)


def _first(value: str) -> str:
    return value.split(",")[0].strip()


def _gnome_layout() -> str | None:
    """The first GNOME input source, e.g. "de" or "us+dvorak"."""
    if not shutil.which("gsettings"):
        return None
    try:
        out = subprocess.run(
            ["gsettings", "get", "org.gnome.desktop.input-sources", "sources"],
            capture_output=True, text=True, timeout=2,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    # [('xkb', 'de'), ('ibus', 'voiceio')]: the first xkb entry
    import ast
    try:
        sources = ast.literal_eval(out.strip().removeprefix("@a(ss) "))
    except (ValueError, SyntaxError):
        return None
    for kind, name in sources if isinstance(sources, list) else []:
        if kind == "xkb":
            return name
    return None


def _kde_layout() -> str | None:
    path = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "kxkbrc"
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read(path, encoding="utf-8")
        layout = parser.get("Layout", "LayoutList", fallback="")
        variant = parser.get("Layout", "VariantList", fallback="")
    except (OSError, configparser.Error, UnicodeDecodeError):
        return None
    if not _first(layout):
        return None
    return _first(layout) + (f"+{_first(variant)}" if _first(variant) else "")


def system_layout() -> str | None:
    """The layout set for the whole system (localectl), e.g. "de" or "us+dvorak"."""
    if not shutil.which("localectl"):
        return None
    try:
        out = subprocess.run(["localectl", "status"], capture_output=True,
                             text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    layout = variant = ""
    for line in out.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "X11 Layout":
            layout = _first(value)
        elif key.strip() == "X11 Variant":
            variant = _first(value)
    return (layout + (f"+{variant}" if variant else "")) if layout else None


@functools.lru_cache(maxsize=1)
def layout() -> str | None:
    """The session's first keyboard layout as "layout[+variant]", or None
    when nothing says. Read once per daemon."""
    env = os.environ.get("XKB_DEFAULT_LAYOUT", "")
    if _first(env):
        variant = _first(os.environ.get("XKB_DEFAULT_VARIANT", ""))
        return _first(env) + (f"+{variant}" if variant else "")
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
    found = None
    if "gnome" in desktop:
        found = _gnome_layout()
    elif "kde" in desktop:
        found = _kde_layout()
    found = found or system_layout()
    if found:
        log.debug("Keyboard layout: %s", found)
    return found


def us_positions() -> bool:
    """The layout puts characters where US QWERTY does. Plain "us" only: a
    variant (dvorak, intl's dead keys) moves or composes them. Unknown
    counts as US, which is what ydotool assumed before this check."""
    found = layout()
    return found is None or found.lower() == "us"


def ydotool_can_type(text: str) -> bool:
    return ascii_typeable(text) and us_positions()
