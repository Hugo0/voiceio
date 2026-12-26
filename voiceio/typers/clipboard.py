"""Clipboard-based text injection, the universal fallback."""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading

from voiceio import clipboard_read
from voiceio.backends import ProbeResult
from voiceio.safelog import SystemProblem
from voiceio.typers import macos_keys, paste
from voiceio.typers.base import KeystrokeTyper, run_helper

log = logging.getLogger(__name__)

# Long enough for the target app to have read the clipboard after the paste
# keystroke; each further paste of a streaming burst restarts the wait.
RESTORE_DELAY_SECS = 0.5
# A copy tool that hangs must fail the paste (and trigger the typer
# fallback), not stall the dictation.
COPY_TIMEOUT_SECS = 3


def _no_virtual_keyboard() -> bool:
    """GNOME and KDE refuse the protocol wtype presses keys with."""
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "").lower()
    return "gnome" in desktop or "kde" in desktop


class ClipboardTyper(KeystrokeTyper):
    """Type text by copying to clipboard and simulating Ctrl+V / Cmd+V.

    On Linux the paste keystroke is ``paste_keys``, or ``terminal_paste_keys``
    while a detectable terminal has focus (see typers/paste.py). With
    ``restore_clipboard`` the user's clipboard text comes back once the paste
    has been read, unless something else was copied since.
    """

    name = "clipboard"
    # The last text was not pasted, only copied: the user has to paste it.
    in_clipboard = False

    def __init__(self, platform=None, paste_keys: str = "ctrl+v",
                 terminal_paste_keys: str = "", restore_clipboard: bool = False,
                 paste_tool: str | None = None):
        self._keys = paste.PasteKeys(paste_keys, terminal_paste_keys)
        self._paste_mods, self._paste_key = self._keys.mods, self._keys.key
        self._restore_clipboard = restore_clipboard
        self._restore_lock = threading.Lock()
        self._restore_timer: threading.Timer | None = None
        self._restore_seq = 0
        self._saved: str | None = None
        self._pasted = ""
        self._copy_cmd: list[str] | None = None
        self._paste_tool: str | None = None   # "ydotool" | "wtype" | "xdotool" | "win32_pynput"
        self._delete_tool: list[str] | None = None
        self._tools_resolved = False
        self._pynput_kb = None  # cached pynput Controller for Windows
        # Wayland: only this paste tool (the ydotool typer pasting text it
        # cannot type), instead of the first usable one.
        self._only_tool = paste_tool

    def _resolve_tools(self) -> None:
        """Detect available tools once and cache."""
        if self._tools_resolved:
            return
        self._tools_resolved = True

        if sys.platform == "darwin":
            if shutil.which("pbcopy"):
                self._copy_cmd = ["pbcopy"]
            return

        if sys.platform == "win32":
            self._copy_cmd = ["win32_pyperclip"]  # use pyperclip (ctypes Win32 API)
            self._paste_tool = "win32_pynput"
            self._delete_tool = ["win32_pynput"]
            log.debug("Clipboard typer: Windows mode (pyperclip + pynput)")
            return

        session = os.environ.get("XDG_SESSION_TYPE", "")
        if session == "wayland" or os.environ.get("WAYLAND_DISPLAY"):
            if shutil.which("wl-copy"):
                self._copy_cmd = ["wl-copy", "--"]
                for tool in ("ydotool", "wtype"):
                    if self._only_tool not in (None, tool):
                        continue
                    if tool == "wtype" and _no_virtual_keyboard():
                        continue
                    if tool == "ydotool" and not self._ydotool_usable():
                        # An installed ydotool without its daemon (or
                        # /dev/uinput) fails every paste; wtype may work.
                        continue
                    if shutil.which(tool):
                        self._paste_tool = tool
                        self._delete_tool = [tool]
                        break
        else:
            if shutil.which("xclip") and shutil.which("xdotool"):
                self._copy_cmd = ["xclip", "-selection", "clipboard"]
                self._paste_tool = "xdotool"
                self._delete_tool = ["xdotool"]

    @staticmethod
    def _ydotool_usable() -> bool:
        from voiceio.typers import ydotool
        return ydotool.usable()

    def _get_pynput_kb(self):
        """Return a cached pynput keyboard Controller (Windows/macOS)."""
        if self._pynput_kb is None:
            from pynput.keyboard import Controller
            self._pynput_kb = Controller()
        return self._pynput_kb

    def reset_tools(self) -> None:
        """Clear cached tool resolution so next probe re-detects."""
        self._copy_cmd = None
        self._paste_tool = None
        self._delete_tool = None
        self._tools_resolved = False

    def probe(self) -> ProbeResult:
        self._resolve_tools()
        if self._copy_cmd is None or (
            sys.platform not in ("darwin", "win32") and self._paste_tool is None
        ):
            return ProbeResult(
                ok=False,
                reason="No clipboard tool found",
                fix_hint="Install xclip + xdotool (X11), wl-copy + ydotool/wtype (Wayland), or pbcopy (macOS).",
            )
        if sys.platform == "win32":
            try:
                import pyperclip  # noqa: F401
            except ImportError:
                return ProbeResult(
                    ok=False,
                    reason="pyperclip not installed",
                    fix_hint="pip install pyperclip",
                )
        return ProbeResult(ok=True)

    def _type(self, text: str) -> None:
        self._resolve_tools()
        self.in_clipboard = sys.platform not in ("darwin", "win32") and self._paste_tool is None
        if not self._restore_clipboard or self.in_clipboard:
            self._paste(text)
            return
        with self._restore_lock:
            if self._restore_timer is None:   # first paste of a burst
                self._saved = clipboard_read.read_clipboard()
            else:
                self._restore_timer.cancel()
            try:
                self._paste(text)
            finally:
                self._pasted = text
                self._restore_seq += 1
                self._restore_timer = threading.Timer(
                    RESTORE_DELAY_SECS, self._restore_saved, args=(self._restore_seq,))
                self._restore_timer.daemon = True
                self._restore_timer.start()

    def _restore_saved(self, seq: int) -> None:
        """Put the user's clipboard text back, if what we pasted is still there
        (they may have copied something since). Text only: an image or file
        that was on the clipboard is not restored."""
        with self._restore_lock:
            if seq != self._restore_seq:   # a later paste rescheduled this
                return
            self._restore_timer = None
            saved, self._saved = self._saved, None
            if saved is None:
                return
            current = clipboard_read.read_clipboard()
            if current is not None and current.strip() == self._pasted.strip():
                clipboard_read.copy_text(saved)
                log.debug("Restored the clipboard after pasting")

    def _paste(self, text: str) -> None:
        self._resolve_tools()

        if sys.platform == "darwin":
            _copy(["pbcopy"], text)
            macos_keys.paste()
            return

        if sys.platform == "win32":
            import pyperclip
            pyperclip.copy(text)
            import time
            time.sleep(0.05)
            from pynput.keyboard import Key
            kb = self._get_pynput_kb()
            with kb.pressed(Key.ctrl):
                kb.tap("v")
            log.debug("Clipboard typed %d chars via pyperclip+pynput", len(text))
            return

        if self._copy_cmd is None:
            raise SystemProblem("No clipboard tools available")

        # No captured pipes: xclip and wl-copy fork a child that keeps the
        # selection and inherits stdout/stderr, so a captured pipe never
        # reaches EOF and run() blocked until something else was copied —
        # nothing got pasted (found by packaging/ci/typing_e2e.py).
        _copy(self._copy_cmd, text)
        if self._paste_tool:
            paste.press(self._paste_tool, *self._keys.for_focus())

    def _delete(self, n: int) -> None:
        self._resolve_tools()

        tool = self._delete_tool[0] if self._delete_tool else None
        if tool in ("xdotool", "ydotool", "wtype"):
            ydotool_v1 = True
            if tool == "ydotool":
                from voiceio.typers.ydotool import _needs_daemon
                ydotool_v1 = _needs_daemon()
            run_helper(paste.backspace_command(tool, n, ydotool_v1=ydotool_v1), "delete")
        elif tool == "win32_pynput":
            from pynput.keyboard import Key
            kb = self._get_pynput_kb()
            for _ in range(n):
                kb.tap(Key.backspace)
        elif sys.platform == "darwin":
            macos_keys.backspace(n)


def _copy(cmd: list[str], text: str) -> None:
    """Put text on the clipboard with a copy tool. Output goes to DEVNULL,
    never a captured pipe: xclip and wl-copy fork a child that holds the
    selection and would keep the pipe open. Failures raise HelperError,
    which carries only the tool name, never the text."""
    from voiceio.typers.base import HelperError
    try:
        subprocess.run(cmd, input=text.encode(), check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       timeout=COPY_TIMEOUT_SECS)
    except subprocess.CalledProcessError as e:
        raise HelperError(cmd[0], "copy", e.returncode) from None
    except subprocess.TimeoutExpired:
        raise HelperError(cmd[0], "copy", None) from None
