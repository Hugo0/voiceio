"""Hotkey wiring: GNOME custom shortcut, tiling-WM bind lines, live hotkey test."""
from __future__ import annotations

import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from voiceio.ui import BOLD, CYAN, DIM, GREEN, RED, RESET, YELLOW


def _wm_bind_lines(hotkey: str) -> list[tuple[str, str]]:
    """Config lines binding ``hotkey`` to `voiceio toggle` per tiling WM."""
    *mods, key = hotkey.lower().split("+")
    hypr = {"super": "SUPER", "meta": "SUPER", "win": "SUPER", "ctrl": "CTRL",
            "alt": "ALT", "shift": "SHIFT"}
    sway = {"super": "Mod4", "meta": "Mod4", "win": "Mod4", "ctrl": "Ctrl",
            "alt": "Alt", "shift": "Shift"}
    hypr_mods = " ".join(hypr.get(m, m.upper()) for m in mods)
    sway_combo = "+".join([*(sway.get(m, m) for m in mods), key])
    return [
        # Hyprland writes and prefers hyprland.lua since 0.55 (May 2026).
        ("hyprland.lua", f'hl.bind("{" + ".join([*hypr_mods.split(), key.upper()])}", '
                         'hl.dsp.exec_cmd("voiceio toggle"))'),
        ("hyprland.conf", f"bind = {hypr_mods}, {key.upper()}, exec, voiceio toggle"),
        ("i3/sway", f"bindsym {sway_combo} exec voiceio toggle"),
    ]


def _toggle_command() -> str | None:
    """Absolute `voiceio toggle` command: GNOME doesn't know about venvs."""
    venv_path = Path(sys.prefix) / "bin" / "voiceio"
    if venv_path.exists():
        return f"{shlex.quote(str(venv_path.resolve()))} toggle"
    found = shutil.which("voiceio")
    return f"{shlex.quote(str(Path(found).resolve()))} toggle" if found else None


_GNOME_KEYS = "org.gnome.settings-daemon.plugins.media-keys"
_GNOME_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/voiceio/"


def remove_gnome_shortcut() -> bool:
    """Take back what _setup_gnome_shortcut added. True if there was one."""
    import ast
    try:
        listed = subprocess.run(["gsettings", "get", _GNOME_KEYS, "custom-keybindings"],
                                capture_output=True, text=True, timeout=3)
        if listed.returncode != 0 or _GNOME_PATH not in listed.stdout:
            return False
        rest = [p for p in ast.literal_eval(listed.stdout.strip()) if p != _GNOME_PATH]
        done = subprocess.run(["gsettings", "set", _GNOME_KEYS, "custom-keybindings", str(rest)],
                              capture_output=True, timeout=3)
        subprocess.run(["gsettings", "reset-recursively", f"{_GNOME_KEYS}.custom-keybinding:{_GNOME_PATH}"],
                       capture_output=True, timeout=3)
        return done.returncode == 0
    except (OSError, subprocess.TimeoutExpired, ValueError, SyntaxError):
        return False


def _setup_gnome_shortcut(hotkey: str) -> bool:
    toggle_path = _toggle_command()
    if not toggle_path:
        print(f"  {RED}✗{RESET} voiceio not found on PATH")
        return False

    print(f"  {DIM}Command: {toggle_path}{RESET}")

    schema, path = _GNOME_KEYS, _GNOME_PATH

    # Convert "super+v" -> "<Super>v"
    parts = hotkey.split("+")
    gnome_combo = "".join(f"<{p.capitalize()}>" for p in parts[:-1]) + parts[-1]

    try:
        subprocess.run([
            "gsettings", "set", f"{schema}.custom-keybinding:{path}",
            "name", "voiceio toggle"
        ], check=True, capture_output=True)
        subprocess.run([
            "gsettings", "set", f"{schema}.custom-keybinding:{path}",
            "command", toggle_path
        ], check=True, capture_output=True)
        subprocess.run([
            "gsettings", "set", f"{schema}.custom-keybinding:{path}",
            "binding", gnome_combo
        ], check=True, capture_output=True)

        result = subprocess.run(
            ["gsettings", "get", schema, "custom-keybindings"],
            capture_output=True, text=True, check=True
        )
        current = result.stdout.strip()
        if path not in current:
            if current == "@as []":
                new = f"['{path}']"
            else:
                new = current.rstrip("]") + f", '{path}']"
            subprocess.run([
                "gsettings", "set", schema, "custom-keybindings", new
            ], check=True, capture_output=True)

        return True
    except Exception as e:
        print(f"  {RED}✗{RESET} Failed: {e}")
        return False


def _test_hotkey(hotkey: str, backend: str) -> bool:
    """Does pressing the shortcut reach voiceio?"""
    from voiceio import platform as plat
    from voiceio.hotkeys import chain
    from voiceio.hotkeys.socket_backend import SOCKET_PATH
    print(f"\n  {CYAN}Testing hotkey: {BOLD}{hotkey}{RESET}")
    try:
        listener = None
        if backend != "socket":
            listener = chain.select(plat.detect(), override=backend)
            backend = listener.name     # "auto" may well be the socket
    except Exception as e:  # noqa: BLE001
        print(f"\n  {RED}✗{RESET} Backend failed: {e}")
        return False
    print(f"  {DIM}Backend: {backend}{RESET}")
    if backend != "socket":
        return _hears_the_keys(hotkey, listener)
    if sys.platform == "win32":
        return _hears_the_keys(hotkey, listener or chain.select(plat.detect(), override=backend))
    # A running daemon keeps its socket: it goes aside and comes back, unless
    # the daemon started again meanwhile and has a new one.
    aside = SOCKET_PATH.with_name(SOCKET_PATH.name + ".aside")
    if SOCKET_PATH.exists():
        SOCKET_PATH.replace(aside)
    try:
        return _hears_the_command(hotkey)
    finally:
        if SOCKET_PATH.exists():
            aside.unlink(missing_ok=True)
        elif aside.exists():
            aside.replace(SOCKET_PATH)


def _hears_the_keys(hotkey: str, listener) -> bool:
    """With evdev or pynput: listen as the daemon does."""
    pressed = threading.Event()
    before = _daemon_state()
    try:
        listener.start(hotkey, pressed.set)
    except Exception as e:  # noqa: BLE001
        print(f"\n  {RED}✗{RESET} Backend failed: {e}")
        return False
    print(f"\n  {YELLOW}Press {BOLD}{hotkey}{RESET}{YELLOW} now...{RESET}", end="", flush=True)
    end = time.monotonic() + _PRESS_SECS
    while time.monotonic() < end:
        # The daemon may be quicker than this: what it said last is only taken
        # for the state before the press if no press followed.
        state = _daemon_state()
        if pressed.wait(0.1):
            break
        before = state
    listener.stop()
    if ok := pressed.is_set():
        _undo_in_the_daemon(before)
        print(f"\r  {GREEN}✓{RESET} Hotkey works!                    ")
    else:
        print(f"\r  {RED}✗{RESET} No hotkey detected after 10s      ")
    return ok


_PRESS_SECS = 10.0
# How long the daemon may take from the press to say that it is recording, which
# it does before it opens the microphone. A later one is the user's.
_DAEMON_STARTS_SECS = 1.0


def _daemon_state() -> str:
    """What a running voiceio does: idle, recording or finalizing. "": none runs."""
    from voiceio import config
    try:
        return config.STATE_PATH.read_text().strip()
    except OSError:
        return ""


def _undo_in_the_daemon(before: str) -> None:
    """A running voiceio may have heard the same keys, and be recording now. It
    is told to drop that, but never a dictation begun before the test."""
    from voiceio import control
    end = time.monotonic() + _DAEMON_STARTS_SECS
    while before == "idle" and time.monotonic() < end:
        if _daemon_state() not in ("idle", ""):
            try:
                control.send("cancel")
            except OSError:
                pass
            return
        time.sleep(0.05)


def _hears_the_command(hotkey: str) -> bool:
    """With a shortcut of the desktop: does it run `voiceio toggle`?"""
    from voiceio.hotkeys.socket_backend import SOCKET_PATH

    def message(timeout: float, before=lambda: None) -> str:
        """The first word a shortcut sends within `timeout`, or ""."""
        ours = None
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
            try:
                s.bind(str(SOCKET_PATH))    # fails if the daemon has started again meanwhile
                ours = SOCKET_PATH.stat().st_ino
                before()
                end = time.monotonic() + timeout
                while (left := end - time.monotonic()) > 0:
                    s.settimeout(left)
                    word = s.recv(64).decode(errors="replace")
                    if word in ("toggle", "press"):     # "press": a hold-to-talk binding
                        return word
            except (OSError, subprocess.SubprocessError):
                pass
            finally:
                try:
                    if ours is not None and SOCKET_PATH.stat().st_ino == ours:
                        SOCKET_PATH.unlink()
                except OSError:
                    pass
        return ""

    if message(10.0, lambda: print(f"\n  {YELLOW}Press {BOLD}{hotkey}{RESET}{YELLOW} now (in any window)...{RESET}",
                                   end="", flush=True)):
        print(f"\r  {GREEN}✓{RESET} Hotkey works!                    ")
        return True
    print(f"\r  {RED}✗{RESET} No hotkey detected after 10s      ")

    print(f"\n  {DIM}Diagnosing...{RESET}")
    command = _toggle_command()
    print(f"  {DIM}Running voiceio toggle directly...{RESET}", end="", flush=True)
    if command and message(3.0, lambda: subprocess.run(shlex.split(command), capture_output=True, timeout=3)):
        print(f" {GREEN}OK{RESET}")
        print(f"\n  {YELLOW}ℹ{RESET}  voiceio toggle works, but the shortcut didn't fire.")
        print("    The shortcut may need a moment to register, or")
        print(f"    {BOLD}{hotkey}{RESET} may conflict with an existing shortcut.")
    else:
        print(f" {RED}FAIL{RESET}")
        print(f"\n  {YELLOW}ℹ{RESET}  voiceio toggle itself failed. This is unexpected.")
    return False
