#!/usr/bin/env python3
"""The recording bubble's own process on Linux: a GTK4 layer-shell surface.

Spawned by ``voiceio.bubble`` under a python3 that has the distro's GObject
bindings (see ``PROBE``), and driven by the line protocol in ``_panel.py``.

It must never take focus or input: voiceio pastes into the focused app. A
layer-shell surface with keyboard mode "none" can't be focused, and an empty
input region lets clicks through. Wayland compositors without layer-shell
(GNOME) and X11 sessions fail the probe, and no bubble starts there.

Never print or log the text: it is what the user said. Imports only the
standard library and GObject bindings, and those only inside functions.
"""
from __future__ import annotations

import os
import signal
import sys
import threading

if __package__:
    from voiceio.bubble._panel import PLACEHOLDER, parse
else:   # run as a script, by a python that has no voiceio
    from _panel import PLACEHOLDER, parse

BOTTOM_MARGIN = 48
LINE_CHARS = 64      # longer text wraps; the daemon sends 200 bytes at most

# gtk4-layer-shell only works when it is loaded before libwayland-client,
# which importing Gtk pulls in.
_LOAD = """\
import ctypes
ctypes.CDLL("libgtk4-layer-shell.so.0")
import gi
gi.require_version("Gtk", "4.0")
gi.require_version("Gtk4LayerShell", "1.0")
from gi.repository import Gtk, Gtk4LayerShell
"""
# For platform.find_system_python: bindings there (pycairo's too, or the pill
# would take clicks), and a compositor that has the protocol. Not an assert:
# PYTHONOPTIMIZE drops those.
PROBE = _LOAD + """\
import cairo
gi.require_foreign("cairo")
if not (Gtk.init_check() and Gtk4LayerShell.is_supported()):
    raise SystemExit(1)
"""

CSS = """
window.voiceio-bubble { background: transparent; }
.voiceio-pill {
  background: rgba(26, 26, 26, 0.90);
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 18px;
  padding: 8px 15px;
}
.voiceio-pill label { color: rgba(255, 255, 255, 0.60); font-weight: 500; }
.voiceio-pill label.words { color: rgba(255, 255, 255, 0.92); }
/* Not a Gtk.Spinner: that is an icon, and blank where the theme's can't be drawn. */
.voiceio-busy {
  border: 2px solid rgba(255, 255, 255, 0.20); border-top-color: rgba(255, 255, 255, 0.85);
  border-radius: 8px; min-width: 11px; min-height: 11px;
  animation: voiceio-turn 1s linear infinite;
}
@keyframes voiceio-turn { to { transform: rotate(1turn); } }
.voiceio-dot {
  background: #ff453a; border-radius: 5px; min-width: 9px; min-height: 9px;
  animation: voiceio-pulse 0.75s ease-in-out infinite alternate;
}
@keyframes voiceio-pulse { from { opacity: 1; } to { opacity: 0.25; } }
"""


class Bubble:
    """The pill and its states. Main thread only."""

    def __init__(self) -> None:
        from gi.repository import Gdk, Gtk, Gtk4LayerShell, Pango

        self.state = "idle"
        self.text = ""

        css = Gtk.CssProvider()
        css.load_from_data(CSS.encode(), -1)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        window = Gtk.Window(decorated=False, resizable=False, focusable=False)
        window.add_css_class("voiceio-bubble")
        Gtk4LayerShell.init_for_window(window)
        Gtk4LayerShell.set_namespace(window, "voiceio-bubble")
        Gtk4LayerShell.set_layer(window, Gtk4LayerShell.Layer.OVERLAY)
        Gtk4LayerShell.set_keyboard_mode(window, Gtk4LayerShell.KeyboardMode.NONE)
        Gtk4LayerShell.set_anchor(window, Gtk4LayerShell.Edge.BOTTOM, True)
        Gtk4LayerShell.set_margin(window, Gtk4LayerShell.Edge.BOTTOM, BOTTOM_MARGIN)
        window.connect("map", self._let_clicks_through)

        pill = Gtk.Box(spacing=10)
        pill.add_css_class("voiceio-pill")
        self._dot = Gtk.Box(valign=Gtk.Align.CENTER)
        self._dot.add_css_class("voiceio-dot")
        self._busy = Gtk.Box(valign=Gtk.Align.CENTER)
        self._busy.add_css_class("voiceio-busy")
        self._label = Gtk.Label(wrap=True, wrap_mode=Pango.WrapMode.WORD_CHAR,
                                natural_wrap_mode=Gtk.NaturalWrapMode.WORD,
                                max_width_chars=LINE_CHARS, xalign=0.0)
        for child in (self._dot, self._busy, self._label):
            pill.append(child)
        window.set_child(pill)
        self.window = window

    @staticmethod
    def _let_clicks_through(window) -> None:
        try:
            import cairo
            window.get_surface().set_input_region(cairo.Region())
        except Exception as e:   # better no pill than one that takes clicks
            print(f"bubble: clicks would not pass through ({type(e).__name__})",
                  file=sys.stderr, flush=True)
            os._exit(1)   # a GTK callback swallows SystemExit

    def handle(self, command: str, argument: str) -> None:
        if command == "text":
            self.text = argument
            if self.state != "idle":
                self.render()
        elif command in ("recording", "processing"):
            self.state = command
            self.render()
            self.window.set_visible(True)
        elif command == "idle":
            self.state = "idle"
            self.window.set_visible(False)
            self.text = ""
            self._label.set_text("")

    def render(self) -> None:
        """Put the current state and text into the widgets."""
        recording = self.state == "recording"
        self._dot.set_visible(recording)
        self._busy.set_visible(not recording)
        self._label.set_text(self.text or PLACEHOLDER.get(self.state, ""))
        if recording and self.text:
            self._label.add_css_class("words")
        else:
            self._label.remove_css_class("words")


def main() -> None:
    # As in _panel.py: the daemon says when to go (quit, or EOF), not Ctrl-C.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    exec(_LOAD, {})   # noqa: S102 (the constant above: the load order matters)
    from gi.repository import GLib, Gtk

    if not Gtk.init_check():
        sys.exit("bubble: no display")
    loop = GLib.MainLoop()
    bubble = Bubble()

    def handle(command: str, argument: str) -> bool:
        try:
            bubble.handle(command, argument)
        except Exception as e:   # the type only: a message could quote the text
            print(f"bubble: {type(e).__name__} on {command!r}", file=sys.stderr, flush=True)
        return GLib.SOURCE_REMOVE

    def read_commands() -> None:
        for raw in sys.stdin.buffer:
            command, argument = parse(raw.decode("utf-8", errors="replace"))
            if command == "quit":
                break
            GLib.idle_add(handle, command, argument)
        GLib.idle_add(loop.quit)

    threading.Thread(target=read_commands, daemon=True, name="bubble-commands").start()
    loop.run()


if __name__ == "__main__":
    main()
