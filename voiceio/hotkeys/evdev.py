"""Evdev hotkey backend: reads /dev/input directly."""
from __future__ import annotations

import logging
import os
import select
import shlex
import threading
import time
from pathlib import Path
from typing import Callable

from voiceio.backends import ProbeResult
from voiceio.hotkeys.base import DEBOUNCE_SECS

log = logging.getLogger(__name__)

UACCESS_RULE_NAME = "60-voiceio-uaccess.rules"
UACCESS_RULE_PATH = f"/etc/udev/rules.d/{UACCESS_RULE_NAME}"
_UACCESS_RULE_SRC = Path(__file__).resolve().parent.parent / "data" / UACCESS_RULE_NAME


def uaccess_rule() -> str:
    """The rule line(s) of the shipped udev rule, comments stripped."""
    lines = _UACCESS_RULE_SRC.read_text().splitlines()
    return "".join(f"{ln}\n" for ln in lines if ln.strip() and not ln.startswith("#"))


def uaccess_install_cmd() -> list[str]:
    """argv that installs the uaccess rule and applies it, as root.

    One root ``sh -c`` so the whole privileged action shows as a single
    string in doctor's consent prompt. It starts with ``sudo``;
    platform.privileged_argv swaps that for doas or pkexec when needed, and
    the script itself never calls sudo. `mkdir -p` because some distros
    (Gentoo) ship no /etc/udev/rules.d. `trigger` re-runs the rules for
    existing input devices, so access is granted immediately — no re-login,
    unlike the `input` group.
    """
    script = (
        f"mkdir -p {shlex.quote(str(Path(UACCESS_RULE_PATH).parent))} "
        f"&& printf %s {shlex.quote(uaccess_rule())} > {UACCESS_RULE_PATH} "
        "&& udevadm control --reload-rules "
        "&& udevadm trigger --subsystem-match=input --action=change"
    )
    return ["sudo", "sh", "-c", script]


# Shown by setup and doctor instead of a failing evdev check.
NOT_NEEDED_ON_X11 = "optional, not needed: pynput handles the hotkey on X11"


def evdev_optional(display_server: str, pynput_ok: bool, backend: str = "auto") -> bool:
    """True when evdev access is not needed: on X11 the chain tries pynput
    first, so a working pynput covers the hotkey. Not when the config pins
    the evdev backend, and never on Wayland, where evdev is the only
    physical listener.
    """
    return display_server == "x11" and pynput_ok and backend != "evdev"


def _pynput_covers_hotkey() -> bool:
    try:
        from voiceio.config import load
        from voiceio.hotkeys.pynput_backend import PynputHotkey
        from voiceio.platform import _detect_display_server
        return evdev_optional(_detect_display_server(), PynputHotkey().probe().ok,
                              load().hotkey.backend)
    except Exception:
        return False


def nixos_hint() -> str:
    return (
        "in configuration.nix: services.udev.extraRules = ''"
        + uaccess_rule().strip()
        + "''; (or enable the voiceio flake's programs.voiceio), then rebuild"
    )


def access_hint() -> str:
    """Short human hint for granting evdev access, used by app and wizard."""
    from voiceio.platform import is_nixos
    if is_nixos():
        return nixos_hint()
    return (
        f"`voiceio doctor --fix` installs {UACCESS_RULE_PATH} (works at once). "
        "Fallback: sudo usermod -aG input $USER, then log out/in"
    )


class _Combo:
    """Key events → hotkey edges, shared by every keyboard's reader thread.

    A press fires when the key goes down with its modifiers held (debounced);
    the release fires when that same key comes up — only after a press that
    fired, whatever happened to the modifiers meanwhile.
    """

    _UP, _DOWN = 0, 1   # evdev key values; 2 is autorepeat, ignored

    def __init__(self, key_code: int, required: list[set[int]]):
        self._key = key_code
        self._required = required
        self._pressed: set[int] = set()
        self._last_press = float("-inf")
        self._fired = False

    def feed(self, code: int, value: int, now: float) -> str | None:
        if value == self._DOWN:
            self._pressed.add(code)
            if (code == self._key and all(group & self._pressed for group in self._required)
                    and now - self._last_press >= DEBOUNCE_SECS):
                self._last_press = now
                self._fired = True
                return "press"
        elif value == self._UP:
            self._pressed.discard(code)
            if code == self._key and self._fired:
                self._fired = False
                return "release"
        return None


class EvdevHotkey:
    """Hotkey detection via Linux evdev (needs read access to /dev/input)."""

    name = "evdev"

    def probe(self) -> ProbeResult:
        try:
            import evdev  # noqa: F401
        except ImportError:
            from voiceio.platform import desktop_dep_hint
            return ProbeResult(ok=False, reason="evdev package not installed",
                               fix_hint=desktop_dep_hint("evdev"))

        # OK if *any* device is readable. A per-device ACL (udev `uaccess`)
        # grants keyboards only, so the first node being unreadable proves
        # nothing.
        denied = False
        for path in sorted(Path("/dev/input/").glob("event*")):
            try:
                with open(path, "rb"):
                    return ProbeResult(ok=True)
            except PermissionError:
                denied = True
            except OSError:
                continue
        if denied:
            from voiceio.platform import is_nixos
            if is_nixos():
                # /etc is read-only on NixOS; the rule must be declared.
                return ProbeResult(
                    ok=False, reason="No permission to read /dev/input",
                    fix_hint=nixos_hint(),
                )
            if _pynput_covers_hotkey():
                # The udev rule needs root; don't offer it for nothing.
                return ProbeResult(ok=False, reason="No permission to read /dev/input",
                                   fix_hint=NOT_NEEDED_ON_X11)
            return ProbeResult(
                ok=False, reason="No permission to read /dev/input",
                fix_hint=(
                    f"install udev rule {UACCESS_RULE_PATH} (grants the logged-in "
                    "user its keyboards, no re-login). Fallback: "
                    "sudo usermod -aG input $USER, then log out/in"
                ),
                fix_cmd=uaccess_install_cmd(),
            )
        return ProbeResult(ok=False, reason="No input devices found")

    def start(self, combo: str, on_trigger: Callable[[], None],
              on_release: Callable[[], None] | None = None) -> None:
        import evdev
        from evdev import ecodes

        MODIFIER_MAP = {
            "super": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
            "ctrl": {ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL},
            "alt": {ecodes.KEY_LEFTALT, ecodes.KEY_RIGHTALT},
            "shift": {ecodes.KEY_LEFTSHIFT, ecodes.KEY_RIGHTSHIFT},
        }

        KEY_MAP = {
            **{chr(c): getattr(ecodes, f"KEY_{chr(c).upper()}") for c in range(ord("a"), ord("z") + 1)},
            **{str(i): getattr(ecodes, f"KEY_{i}") for i in range(10)},
            **{f"f{i}": getattr(ecodes, f"KEY_F{i}") for i in range(1, 13)},
            "space": ecodes.KEY_SPACE,
            "escape": ecodes.KEY_ESC,
            "pause": ecodes.KEY_PAUSE,
            "insert": ecodes.KEY_INSERT,
            "scroll_lock": ecodes.KEY_SCROLLLOCK,
            "print_screen": ecodes.KEY_SYSRQ,
        }

        parts = [p.strip().lower() for p in combo.split("+")]
        required_mods: set[int] = set()
        for mod in parts[:-1]:
            required_mods.update(MODIFIER_MAP.get(mod, set()))
        key_code = KEY_MAP.get(parts[-1])
        if key_code is None:
            raise ValueError(f"Unknown key: {parts[-1]}")

        keyboards = []
        for path in sorted(Path("/dev/input/").glob("event*")):
            try:
                dev = evdev.InputDevice(str(path))
                caps = dev.capabilities(verbose=False)
                if ecodes.EV_KEY in caps:
                    keys = caps[ecodes.EV_KEY]
                    if ecodes.KEY_A in keys and ecodes.KEY_Z in keys:
                        keyboards.append(dev)
            except (PermissionError, OSError):
                continue

        if not keyboards:
            raise RuntimeError("No keyboard devices accessible")

        self._running = threading.Event()
        self._running.set()
        wake_r, wake_w = os.pipe()
        self._wake_r: int | None = wake_r
        self._wake_w: int | None = wake_w
        combo_state = _Combo(key_code, [codes for codes in MODIFIER_MAP.values()
                                        if codes & required_mods])
        lock = threading.Lock()

        def read_device(dev: evdev.InputDevice) -> None:
            try:
                while self._running.is_set():
                    ready, _, _ = select.select([dev.fd, wake_r], [], [])
                    if wake_r in ready or not self._running.is_set():
                        break
                    for event in dev.read():
                        if event.type != ecodes.EV_KEY:
                            continue
                        with lock:
                            edge = combo_state.feed(event.code, event.value, time.monotonic())
                        if edge == "press":
                            on_trigger()
                        elif edge == "release" and on_release is not None:
                            on_release()
            except (OSError, ValueError):
                pass
            finally:
                try:
                    dev.close()
                except OSError:
                    pass

        self._threads = []
        for dev in keyboards:
            t = threading.Thread(target=read_device, args=(dev,), daemon=True)
            t.start()
            self._threads.append(t)

        log.info("Evdev hotkey listener started on %d keyboards", len(keyboards))

    def stop(self) -> None:
        if hasattr(self, "_running"):
            self._running.clear()
        wake_w = getattr(self, "_wake_w", None)
        if wake_w is not None:
            self._wake_w = None
            try:
                os.write(wake_w, b"\x00")
            except OSError:
                pass
            try:
                os.close(wake_w)
            except OSError:
                pass
        for t in getattr(self, "_threads", ()):
            t.join(timeout=1.0)
        self._threads = []
        wake_r = getattr(self, "_wake_r", None)
        if wake_r is not None:
            self._wake_r = None
            try:
                os.close(wake_r)
            except OSError:
                pass
