"""System tray icon with animated recording indicator.

Public API (called from app.py):
    tray.start(quit_callback, toggle_callback)  - launch tray icon
    tray.set_recording(True/False)              - switch visual state
    tray.stop()                                 - tear down

Backend selection:
    Linux: spawns _indicator.py under a system python3 (distro GTK3 +
           AppIndicator3, zero pip deps on Ubuntu/Fedora/Arch).
    Windows, or Linux without AppIndicator3: in-process pystray.
    macOS: none yet (see _MACOS_UNSUPPORTED).
"""
from __future__ import annotations

import atexit
import logging
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable

from voiceio.config import POLISH_LEVELS

log = logging.getLogger(__name__)

_proc: subprocess.Popen | None = None
_theme_dir: Path | None = None
_backend: str | None = None  # "indicator" | "pystray" | None
_icon_names: list[str] = []  # frame order matters: idle, rec, proc (see _start_indicator)
_stdout_thread: threading.Thread | None = None
_polish = "tidy"                                   # the level the menu shows as chosen
_on_polish: Callable[[str], None] | None = None    # the user chose another one

# AppKit status items must be created and updated on the main thread (macOS
# traps otherwise), and the daemon's main thread waits for shutdown.
_MACOS_UNSUPPORTED = "not supported on macOS yet (AppKit needs the main thread)"


_APPINDICATOR_PROBE = (
    "import gi; gi.require_version('Gtk','3.0'); "
    "from gi.repository import Gtk, GLib\n"
    "try:\n"
    "    gi.require_version('AyatanaAppIndicator3','0.1')\n"
    "    from gi.repository import AyatanaAppIndicator3\n"
    "except (ValueError, ImportError):\n"
    "    gi.require_version('AppIndicator3','0.1')\n"
    "    from gi.repository import AppIndicator3\n"
    "print('ok')\n"
)


def _find_system_python() -> str | None:
    """Find an interpreter that has GTK3 + AppIndicator3."""
    from voiceio.platform import find_system_python
    return find_system_python(_APPINDICATOR_PROBE)


def probe_availability() -> tuple[bool, str, str]:
    """Check if a tray icon backend is available.

    Returns (ok, reason, fix_hint) for use by health check / wizard.
    """
    if sys.platform.startswith("linux"):
        py = _find_system_python()
        if py:
            return True, "AppIndicator3 available", ""
        from voiceio.platform import pkg_install
        hint = f"install: {pkg_install('python3-gi', 'gir1.2-ayatanaappindicator3-0.1')}"
        if _pystray_backend() == "xorg":
            # What start() falls back to: an XEmbed icon (KDE and LXQt show
            # it), animated, but without the menu.
            return True, "basic icon (pystray, no menu)", f"for the full menu, {hint}"
        return (
            False,
            "no python3 with GTK3/AppIndicator3 bindings "
            "(set VOICEIO_SYSTEM_PYTHON to override)",
            hint,
        )
    elif sys.platform == "darwin":
        return False, _MACOS_UNSUPPORTED, ""
    elif sys.platform == "win32":
        try:
            import pystray  # noqa: F401
            return True, "pystray available (Win32 tray)", ""
        except ImportError:
            from voiceio.platform import DESKTOP_EXTRA_INSTALL
            return False, "pystray not installed", DESKTOP_EXTRA_INSTALL
    return False, "unsupported platform", ""


def _pystray_backend() -> str | None:
    """The backend pystray picks here ("xorg", "appindicator", ...), or None."""
    try:
        import pystray
    except Exception:  # ImportError, or Xlib errors when there's no X display
        return None
    return pystray.Icon.__module__.rsplit("._", 1)[-1]


def _start_indicator(
    theme_dir: Path,
    icon_names: list[str],
    interval_ms: int,
    system_python: str,
) -> subprocess.Popen:
    from voiceio.tray._icons import FRAME_COUNT
    script = str(Path(__file__).parent / "_indicator.py")
    idle_icons = ",".join(icon_names[0:FRAME_COUNT])
    rec_icons = ",".join(icon_names[FRAME_COUNT:2 * FRAME_COUNT])
    proc_icons = ",".join(icon_names[2 * FRAME_COUNT:])
    return subprocess.Popen(
        [
            system_python, script,
            "--theme-dir", str(theme_dir),
            "--idle-icons", idle_icons,
            "--rec-icons", rec_icons,
            "--proc-icons", proc_icons,
            "--interval", str(interval_ms),
            "--polish-levels", ",".join(POLISH_LEVELS),
            "--polish", _polish,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


_MENU_COMMANDS: dict[str, list[str]] = {
    "correct": ["voiceio", "corrections", "flagged"],
    "history": ["voiceio", "history"],
    "demo": ["voiceio", "demo"],
    "doctor": ["voiceio", "doctor"],
    "report": ["voiceio", "doctor", "--report"],
    "logs": ["voiceio", "service", "logs"],
}


def _read_stderr(proc: subprocess.Popen) -> None:
    """Drain the indicator's stderr so it can never block on a full pipe.

    GTK/AppIndicator emit warnings continuously. With stderr piped and nobody
    reading it, the 64KB pipe buffer fills and the tray process blocks forever
    inside write() — the process stays "alive" (so is_alive() sees nothing
    wrong) while its GLib main loop is frozen, which silently kills the icon
    animation, the menu, AND the registration watchdog that would otherwise
    re-register a dropped icon. Observed live: wchan=anon_pipe_write, icon gone
    for ~2 days. Logged at debug so the diagnostics survive without noise.
    """
    try:
        while proc.poll() is None and proc.stderr:
            line = proc.stderr.readline()
            if not line:
                break
            log.debug("tray: %s", line.decode(errors="replace").rstrip())
    except (OSError, ValueError):
        pass


def _read_stdout(proc: subprocess.Popen, toggle_cb: Callable[[], None]) -> None:
    """Read toggle/menu commands from indicator subprocess stdout."""
    from voiceio.platform import open_in_terminal
    try:
        while proc.poll() is None and proc.stdout:
            line = proc.stdout.readline()
            if not line:
                break
            cmd = line.decode().strip()
            if cmd == "toggle":
                toggle_cb()
            elif cmd.startswith("polish:"):
                _choose_polish(cmd[7:])
            elif cmd.startswith("menu:"):
                action = cmd[5:]
                cli_cmd = _MENU_COMMANDS.get(action)
                if cli_cmd:
                    if not open_in_terminal(cli_cmd, hold=True):
                        log.warning("Failed to open terminal for: %s", action)
    except (OSError, ValueError):
        pass


def _choose_polish(level: str) -> None:
    global _polish
    if level != _polish and level in POLISH_LEVELS and _on_polish is not None:
        _polish = level
        _on_polish(level)


def _send(command: str) -> None:
    if _proc is not None and _proc.stdin is not None and _proc.poll() is None:
        try:
            _proc.stdin.write(f"{command}\n".encode())
            _proc.stdin.flush()
        except (BrokenPipeError, OSError):
            log.debug("Tray subprocess pipe broken")


def _cleanup() -> None:
    global _theme_dir
    if _theme_dir is not None:
        shutil.rmtree(_theme_dir, ignore_errors=True)
        _theme_dir = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def start(
    quit_callback: Callable[[], None],
    toggle_callback: Callable[[], None] | None = None,
    polish: str = "tidy",
    polish_callback: Callable[[str], None] | None = None,
) -> None:
    """Start the tray icon using the best available backend."""
    global _proc, _theme_dir, _backend, _stdout_thread, _icon_names, _polish, _on_polish
    _polish, _on_polish = polish, polish_callback

    if sys.platform == "darwin":
        log.warning("Tray: %s, tray icon disabled", _MACOS_UNSUPPORTED)
        return

    from voiceio.tray._icons import render_to_dir, ANIM_INTERVAL_MS

    _theme_dir, icon_names = render_to_dir()
    _icon_names = icon_names
    atexit.register(_cleanup)

    # Linux: AppIndicator subprocess
    if sys.platform.startswith("linux"):
        system_python = _find_system_python()
        if system_python:
            log.info("Tray: using AppIndicator via %s", system_python)
            _proc = _start_indicator(
                _theme_dir, icon_names, ANIM_INTERVAL_MS, system_python,
            )
            _backend = "indicator"

            # Always drain stderr — unconditionally, and regardless of whether
            # a toggle callback wants stdout. An undrained pipe blocks the tray
            # process mid-write and freezes its GLib loop (see _read_stderr).
            threading.Thread(
                target=_read_stderr, args=(_proc,), daemon=True,
                name="tray-stderr",
            ).start()

            if toggle_callback is not None:
                _stdout_thread = threading.Thread(
                    target=_read_stdout,
                    args=(_proc, toggle_callback),
                    daemon=True,
                    name="tray-stdout",
                )
                _stdout_thread.start()
            return
        else:
            log.info("Tray: no python3 with GTK3/AppIndicator3, trying pystray")

    # macOS or Linux fallback: in-process pystray
    from voiceio.tray._pystray import start as pystray_start

    # pystray needs flat PNG paths — extract from theme dir
    from voiceio.tray._icons import FRAME_COUNT
    apps_dir = _theme_dir / "hicolor"
    # Find the apps subdir
    for d in apps_dir.rglob("apps"):
        idle_path = d / f"{icon_names[0]}.png"
        frame_paths = [d / f"{n}.png" for n in icon_names[FRAME_COUNT:]]
        break
    else:
        log.warning("Tray: could not find icon PNGs")
        _cleanup()
        return

    if pystray_start(quit_callback, idle_path, frame_paths):
        _backend = "pystray"
        log.info("Tray: using pystray")
    else:
        log.warning("Tray: no backend available")
        _cleanup()


def set_recording(recording: bool) -> None:
    """Switch between idle and recording visual states."""
    if _backend == "indicator":
        _send("recording" if recording else "idle")
    elif _backend == "pystray":
        from voiceio.tray._pystray import set_recording as pystray_set
        pystray_set(recording)


def set_polish(level: str) -> None:
    """Mark the polish level in the menu (it was changed elsewhere)."""
    global _polish
    if level == _polish:
        return
    _polish = level
    if _backend == "indicator":
        _send(f"polish {level}")
    elif _backend == "pystray":
        from voiceio.tray._pystray import refresh_menu
        refresh_menu()


def set_processing(processing: bool) -> None:
    """Show processing/finalizing animation in tray icon."""
    if _backend == "indicator":
        _send("processing" if processing else "idle")
    elif _backend == "pystray":
        from voiceio.tray._pystray import set_title
        set_title("voiceio - processing" if processing else "voiceio - idle")


def set_error(error: bool) -> None:
    """Show error state in tray icon (same as idle for now, just updates title)."""
    if _backend == "indicator":
        _send("error" if error else "idle")
    elif _backend == "pystray":
        from voiceio.tray._pystray import set_title
        set_title("voiceio - error" if error else "voiceio - idle")


def is_alive() -> bool:
    """Check if the tray subprocess is still running (indicator backend only)."""
    if _backend == "indicator":
        return _proc is not None and _proc.poll() is None
    # pystray runs in-process; a tray that never started (macOS, no backend)
    # has nothing for restart() to bring back.
    return True


def restart(toggle_callback: Callable[[], None] | None = None) -> bool:
    """Restart a dead indicator subprocess. Returns True on success."""
    global _proc, _stdout_thread

    if _backend != "indicator":
        return False
    if _proc is not None and _proc.poll() is None:
        return True  # still alive

    system_python = _find_system_python()
    if not system_python or _theme_dir is None:
        return False

    if not _icon_names:
        return False
    from voiceio.tray._icons import ANIM_INTERVAL_MS

    log.info("Restarting tray indicator subprocess")
    # Reuse start()'s frame order: re-deriving it by sorting file names
    # interleaved idle-1,idle-10,… and swapped the rec/proc animations.
    _proc = _start_indicator(
        _theme_dir, _icon_names, ANIM_INTERVAL_MS, system_python,
    )
    # Same as start(): an undrained stderr pipe freezes the indicator.
    threading.Thread(
        target=_read_stderr, args=(_proc,), daemon=True, name="tray-stderr",
    ).start()
    if toggle_callback is not None:
        _stdout_thread = threading.Thread(
            target=_read_stdout,
            args=(_proc, toggle_callback),
            daemon=True,
            name="tray-stdout",
        )
        _stdout_thread.start()
    return True


def stop() -> None:
    """Stop the tray icon and clean up."""
    global _proc, _backend, _stdout_thread

    if _backend == "indicator" and _proc is not None:
        _send("quit")
        try:
            _proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            _proc.kill()
        _proc = None
    elif _backend == "pystray":
        from voiceio.tray._pystray import stop as pystray_stop
        pystray_stop()

    _backend = None
    _stdout_thread = None
    _cleanup()
