"""Pynput text injection backend for macOS (and X11 fallback)."""
from __future__ import annotations

import logging
import sys

from voiceio.backends import ProbeResult
from voiceio.typers import macos_keys
from voiceio.typers.base import KeystrokeTyper

log = logging.getLogger(__name__)


class PynputTyper(KeystrokeTyper):
    """Type text via pynput keyboard controller."""

    name = "pynput"

    def __init__(self):
        self._controller = None

    def _get_controller(self):
        if self._controller is None:
            from pynput.keyboard import Controller
            self._controller = Controller()
        return self._controller

    def probe(self) -> ProbeResult:
        try:
            from pynput.keyboard import Controller  # noqa: F401
        except ImportError:
            from voiceio.platform import desktop_dep_hint
            return ProbeResult(ok=False, reason="pynput not installed",
                               fix_hint=desktop_dep_hint("pynput"))

        import os
        session = os.environ.get("XDG_SESSION_TYPE", "")
        if session == "wayland":
            return ProbeResult(ok=False, reason="pynput typing does not work on Wayland")

        if sys.platform == "darwin":
            from voiceio.hotkeys import pynput_backend
            if not pynput_backend._check_macos_accessibility():
                return ProbeResult(ok=False, reason=pynput_backend.NO_ACCESSIBILITY,
                                   fix_hint=pynput_backend.MACOS_PERMISSION_HINT)

        return ProbeResult(ok=True)

    # On macOS not through pynput's Controller: it reads the keyboard layout
    # once, outside TIS_LOCK, and types by key code from then on.

    def _type(self, text: str) -> None:
        if sys.platform == "darwin":
            macos_keys.type_text(text)
            return
        self._get_controller().type(text)

    def _delete(self, n: int) -> None:
        if sys.platform == "darwin":
            macos_keys.backspace(n)
            return
        from pynput.keyboard import Key
        kb = self._get_controller()
        for _ in range(n):
            kb.press(Key.backspace)
            kb.release(Key.backspace)
