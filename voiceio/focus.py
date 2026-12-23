"""Which window has keyboard focus, where the compositor will say.

Hyprland, sway and niri answer over their IPC; an X11 session through
xdotool. GNOME and KDE on Wayland expose nothing to other clients: there
focused_window() is None, and focused_app() asks our IBus engine, which sees
more (ibus/desktop.py). Never raises.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass

log = logging.getLogger(__name__)

_which = functools.lru_cache(maxsize=16)(shutil.which)
_TIMEOUT = 1.0

# Wayland app_id or X11 WM_CLASS, lowercased; reverse-DNS ids also match on
# their last component (org.wezfurlong.wezterm → wezterm).
TERMINALS = frozenset({
    "alacritty", "blackbox", "contour", "cool-retro-term", "deepin-terminal",
    "foot", "footclient", "ghostty", "gnome-terminal", "gnome-terminal-server",
    "guake", "hyper", "kgx", "kitty", "konsole", "lxterminal", "mate-terminal",
    "org.gnome.console", "ptyxis", "qterminal", "rio", "rxvt", "sakura", "st",
    "st-256color", "tabby", "terminator", "terminology", "termite", "tilix",
    "urxvt", "warp", "wezterm", "xfce4-terminal", "xterm", "yakuake",
})


@dataclass(frozen=True)
class FocusedWindow:
    app_id: str      # Wayland app_id, or the X11 WM_CLASS class
    title: str = ""
    terminal: bool = False   # its text field says it is a terminal


def _run(argv: list[str]) -> str | None:
    if not _which(argv[0]):
        return None
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return out.stdout if out.returncode == 0 else None


def _json(argv: list[str]):
    out = _run(argv)
    try:
        return json.loads(out) if out else None
    except ValueError:
        return None


def _hyprland() -> FocusedWindow | None:
    w = _json(["hyprctl", "activewindow", "-j"])
    if not isinstance(w, dict) or not w.get("class"):
        return None
    return FocusedWindow(w["class"], w.get("title") or "")


def _sway() -> FocusedWindow | None:
    stack = [_json(["swaymsg", "-t", "get_tree"])]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        if node.get("focused"):
            app = node.get("app_id") or (node.get("window_properties") or {}).get("class")
            return FocusedWindow(app, node.get("name") or "") if app else None
        stack.extend(node.get("nodes", []) + node.get("floating_nodes", []))
    return None


def _niri() -> FocusedWindow | None:
    w = _json(["niri", "msg", "-j", "focused-window"])
    if not isinstance(w, dict) or not w.get("app_id"):
        return None
    return FocusedWindow(w["app_id"], w.get("title") or "")


def _x11() -> FocusedWindow | None:
    title = (_run(["xdotool", "getactivewindow", "getwindowname"]) or "").strip()
    app = (_run(["xdotool", "getactivewindow", "getwindowclassname"]) or "").strip()
    if not app:   # xdotool before 3.2021 has no getwindowclassname
        wid = (_run(["xdotool", "getactivewindow"]) or "").strip()
        props = _run(["xprop", "-id", wid, "WM_CLASS"]) if wid else None
        # WM_CLASS(STRING) = "instance", "Class"
        names = re.findall(r'"([^"]*)"', props or "")
        app = names[-1] if names else ""
    if not (app or title):
        return None
    return FocusedWindow(app, title)


def focused_window(*, xwayland: bool = False) -> FocusedWindow | None:
    """The focused window, or None when this session cannot tell.

    ``xwayland`` also asks the X server on a Wayland session. Its answer is
    only right while an X11 app has focus, so use it for best-effort context
    (a title for history), never to decide what keys to press.
    """
    env = os.environ
    if env.get("HYPRLAND_INSTANCE_SIGNATURE"):
        return _hyprland()
    if env.get("SWAYSOCK"):
        return _sway()
    if env.get("NIRI_SOCKET"):
        return _niri()
    wayland = env.get("XDG_SESSION_TYPE") == "wayland" or bool(env.get("WAYLAND_DISPLAY"))
    if env.get("DISPLAY") and (xwayland or not wayland):
        return _x11()
    return None


def _first_id(*vals) -> str | None:
    for v in vals:
        if v not in (None, ""):
            return str(v)
    return None


def _sway_focused_id() -> str | None:
    stack = [_json(["swaymsg", "-t", "get_tree"])]
    while stack:
        node = stack.pop()
        if not isinstance(node, dict):
            continue
        if node.get("focused"):
            return _first_id(node.get("id"))
        stack.extend(node.get("nodes", []) + node.get("floating_nodes", []))
    return None


def focused_identity() -> str | None:
    """A token naming the focused window (compositor id or X11 window id),
    or None when this session cannot tell. Equal tokens mean the same
    window; used to decide whether keystrokes that edit text already typed
    still land where that text is. Never asks XWayland on a Wayland
    session: its answer is wrong whenever a native window has focus."""
    env = os.environ
    if env.get("HYPRLAND_INSTANCE_SIGNATURE"):
        w = _json(["hyprctl", "activewindow", "-j"])
        return f"hyprland:{w['address']}" if isinstance(w, dict) and w.get("address") else None
    if env.get("SWAYSOCK"):
        wid = _sway_focused_id()
        return f"sway:{wid}" if wid else None
    if env.get("NIRI_SOCKET"):
        w = _json(["niri", "msg", "-j", "focused-window"])
        wid = _first_id(w.get("id")) if isinstance(w, dict) else None
        return f"niri:{wid}" if wid else None
    wayland = env.get("XDG_SESSION_TYPE") == "wayland" or bool(env.get("WAYLAND_DISPLAY"))
    if env.get("DISPLAY") and not wayland:
        wid = (_run(["xdotool", "getactivewindow"]) or "").strip()
        return f"x11:{wid}" if wid else None
    return None


def focused_app(timeout: float = 0.6) -> FocusedWindow | None:
    """The app a dictation goes to, by whatever this desktop offers, for
    choosing a style. Slower and less certain than focused_window(): nothing
    that presses keys may depend on it."""
    if sys.platform == "darwin":
        return _macos()
    window = focused_window()
    if window is not None or not os.environ.get("WAYLAND_DISPLAY"):
        return window
    # GNOME and KDE. An X11 app is known to the X server; while a Wayland app
    # has focus, the active window there is a nameless one of the compositor.
    window = focused_window(xwayland=True)
    if window is not None and window.title and window.app_id:
        return window
    from voiceio.ibus import ask_engine
    try:
        answer = json.loads(ask_engine("app?", timeout) or "{}")
    except ValueError:
        return None
    if not (answer.get("app") or answer.get("terminal")):
        return None
    return FocusedWindow(answer.get("app", ""), answer.get("title", ""), bool(answer.get("terminal")))


def _macos() -> FocusedWindow | None:
    """The frontmost app's bundle id, from the system's lsappinfo: NSWorkspace
    only follows changes in a process that runs AppKit's main loop."""
    front = (_run(["lsappinfo", "front"]) or "").strip()
    info = _run(["lsappinfo", "info", "-only", "bundleid", front]) if front else None
    m = re.search(r'="([^"]+)"', info or "")
    return FocusedWindow(m[1]) if m else None


def is_terminal(window: FocusedWindow | None) -> bool:
    if window is None:
        return False
    app = window.app_id.lower().removesuffix(".desktop")
    return app in TERMINALS or app.rsplit(".", 1)[-1] in TERMINALS
