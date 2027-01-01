"""Recording bubble: a small floating pill that shows dictation is live.

macOS has no tray icon and no IBus preedit, so without it nothing on screen
says voiceio is listening until text is pasted. The pill sits above the Dock:
a pulsing dot and "Listening" while recording, a spinner while the final
decode runs, nothing when idle. With ``show_text`` it also shows the last words
recognized while recording.

On Linux it is off by default (the tray and the IBus preedit do the same job)
and needs Wayland with layer-shell (KDE, sway, Hyprland, niri; not GNOME), and
the distro's gtk4-layer-shell, PyGObject and pycairo. It is for dictating without IBus:
with ``show_text`` and ``output.type_live = false`` the words appear in the
pill while you speak, and are typed once.

Public API (called from app.py and the watchdog; no-ops until start() ran):
    bubble.start(show_text)   - spawn the helper process (macOS, Linux)
    bubble.show(state)        - "recording", "processing" or "idle" (hidden)
    bubble.set_text(text)     - the words recognized so far (sent only with show_text)
    bubble.is_alive()         - False only for a helper that has exited
    bubble.restart()          - respawn it and show what it showed
    bubble.stop()

AppKit must run on its process's main thread, and the daemon's main thread
waits for shutdown, so the pill lives in its own process (``_panel.py``, on
Linux ``_panel_gtk.py`` under the system python), driven one command per line
on stdin like the Linux tray indicator: ``recording``, ``processing``,
``idle``, ``text <words>``, ``quit``.

Writes never block: the pipe is non-blocking and every line fits in PIPE_BUF,
so a helper that stops reading loses updates instead of freezing the hotkey
lock. The text goes to the helper only; neither side ever logs it. Without
``show_text`` the daemon sends the helper no text at all.
"""
from __future__ import annotations

import importlib.util
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

log = logging.getLogger(__name__)

# PIPE_BUF is 512 bytes on macOS: a line under it is written whole or not at
# all. 200 bytes is more than the pill can show.
_MAX_TEXT_BYTES = 200
_MAX_RESTARTS = 3

_lock = threading.Lock()
_proc: subprocess.Popen | None = None
_command: list[str] = []
_state = "idle"
_text = ""
_restarts = 0
_show_text = False


def tail(text: str) -> str:
    """The end of ``text`` on one line, at most _MAX_TEXT_BYTES of UTF-8."""
    line = " ".join(text.split())
    data = line.encode()
    if len(data) <= _MAX_TEXT_BYTES:
        return line
    return data[-_MAX_TEXT_BYTES:].decode(errors="ignore").lstrip()


def _write(proc: subprocess.Popen, line: str) -> None:
    try:
        os.write(proc.stdin.fileno(), f"{line}\n".encode())
    except BlockingIOError:
        log.debug("Bubble: helper is not reading, dropped an update")
    except (OSError, ValueError):   # the helper exited; the watchdog restarts it
        pass


def _drain_stderr(proc: subprocess.Popen) -> None:
    """Log the helper's stderr (toolkit warnings, crashes) at debug. A full
    pipe would block the helper; see tray._read_stderr."""
    try:
        for line in proc.stderr:
            log.debug("bubble: %s", line.decode(errors="replace").rstrip())
    except (OSError, ValueError):
        pass


def _helper_command() -> list[str] | None:
    """argv of this platform's helper, None (and why, logged) without one."""
    if sys.platform == "darwin":
        if importlib.util.find_spec("AppKit") is None:
            log.info("Bubble: pyobjc (AppKit) not installed, recording bubble off")
            return None
        return [sys.executable, str(Path(__file__).with_name("_panel.py"))]
    if sys.platform == "linux":
        from voiceio.bubble import _panel_gtk
        from voiceio.platform import find_system_python
        python = find_system_python(_panel_gtk.PROBE)
        if python is None:
            log.info("Bubble: needs Wayland with layer-shell (not GNOME), and python3 with "
                     "GTK4, gtk4-layer-shell and pycairo; recording bubble off")
            return None
        return [python, str(Path(_panel_gtk.__file__))]
    return None


def _spawn() -> subprocess.Popen:
    proc = subprocess.Popen(
        _command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    os.set_blocking(proc.stdin.fileno(), False)
    threading.Thread(target=_drain_stderr, args=(proc,), daemon=True,
                     name="bubble-stderr").start()
    return proc


def start(show_text: bool = False) -> None:
    """Spawn the helper. Where there is none (see _helper_command), do nothing.
    ``show_text`` sends it the recognized words too; by default it gets only
    the state."""
    global _proc, _command, _restarts, _state, _text, _show_text
    command = _helper_command()
    if command is None:
        return
    with _lock:
        _command = command
        _proc = _spawn()
        _restarts = 0
        _state, _text = "idle", ""   # what a new helper shows
        _show_text = show_text
    log.info("Bubble: recording bubble on (helper pid %d)", _proc.pid)


def show(state: str) -> None:
    """Show ``state``: recording, processing or idle (hidden). A new
    recording starts with no text."""
    global _state, _text
    with _lock:
        if state == _state:
            return
        if state == "recording":
            _text = ""
        _state = state
        if _proc is not None:
            if state == "recording" and _show_text:
                _write(_proc, "text")
            _write(_proc, state)


def set_text(text: str) -> None:
    """The words recognized so far; the pill shows their end. Dropped here,
    before anything is sent, unless start() was given show_text."""
    global _text
    if not _show_text:
        return
    line = tail(text)
    with _lock:
        if line == _text:
            return
        _text = line
        if _proc is not None:
            _write(_proc, f"text {line}")


def is_alive() -> bool:
    """False only for a helper that was started and has exited."""
    proc = _proc
    return proc is None or proc.poll() is None


def restart() -> None:
    """Respawn a helper that exited and show what it showed. Gives up after
    _MAX_RESTARTS: a helper that keeps dying must not cost a process a minute."""
    global _proc, _restarts
    with _lock:
        if _proc is None or _proc.poll() is None:
            return
        code = _proc.returncode
        if _restarts >= _MAX_RESTARTS:
            log.warning("Bubble: helper exited %d times (last code %s), recording bubble off",
                        _restarts + 1, code)
            _proc = None
            return
        _restarts += 1
        log.warning("Bubble: helper exited (code %s), restarting", code)
        _proc = _spawn()
        if _text:
            _write(_proc, f"text {_text}")
        if _state != "idle":
            _write(_proc, _state)


def stop() -> None:
    global _proc, _state, _text
    with _lock:
        proc, _proc = _proc, None
        _state, _text = "idle", ""
    if proc is None:
        return
    _write(proc, "quit")
    try:
        proc.stdin.close()
    except OSError:
        pass
    try:
        proc.wait(timeout=3)
    except subprocess.TimeoutExpired:
        log.warning("Bubble: helper did not quit within 3s, killing it")
        proc.kill()
