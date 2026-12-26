"""Evdev hotkey backend: reads /dev/input directly."""
from __future__ import annotations

import inspect
import logging
import os
import queue
import select
import shlex
import threading
import time
import weakref
from pathlib import Path
from typing import Callable, ClassVar

from voiceio.backends import ProbeResult
from voiceio.hotkeys import activity
from voiceio.hotkeys.base import DEBOUNCE_SECS
from voiceio.hotkeys.combo import normalize
from voiceio.safelog import SystemProblem

log = logging.getLogger(__name__)

# The kernel's names (KEY_…) for the keys a config calls otherwise.
_NAMED_KEYS = {
    "space": "SPACE", "escape": "ESC", "enter": "ENTER", "tab": "TAB", "backspace": "BACKSPACE",
    "delete": "DELETE", "insert": "INSERT", "home": "HOME", "end": "END", "page_up": "PAGEUP",
    "page_down": "PAGEDOWN", "left": "LEFT", "right": "RIGHT", "up": "UP", "down": "DOWN",
    "pause": "PAUSE", "scroll_lock": "SCROLLLOCK", "num_lock": "NUMLOCK", "caps_lock": "CAPSLOCK",
    "print_screen": "SYSRQ", "menu": "COMPOSE",
    ",": "COMMA", ".": "DOT", "/": "SLASH", ";": "SEMICOLON", "'": "APOSTROPHE", "`": "GRAVE",
    "-": "MINUS", "=": "EQUAL", "[": "LEFTBRACE", "]": "RIGHTBRACE", "\\": "BACKSLASH",
}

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


# Keyboards that exist to inject keystrokes (ydotool's daemon): what they
# type is voiceio's own output (a Ctrl+V paste), never a hotkey press.
INJECTOR_NAMES = ("ydotoold", "ydotool", "dotool")


def _is_injector(dev) -> bool:
    name = str(getattr(dev, "name", "") or "").lower()
    return any(n in name for n in INJECTOR_NAMES)


def _may_be_a_keyboard(path: Path) -> bool:
    """False for what start() would not listen to: a gamepad, an injector."""
    import evdev
    from evdev import ecodes
    try:
        dev = evdev.InputDevice(str(path))
    except OSError:
        return True     # can't tell
    try:
        keys = dev.capabilities(verbose=False).get(ecodes.EV_KEY, ())
        return ecodes.KEY_A in keys and ecodes.KEY_Z in keys and not _is_injector(dev)
    except OSError:
        return True
    finally:
        dev.close()


def _accepts_at(fn) -> bool:
    """Whether a hotkey callback takes the event's arrival time (`at=`)."""
    try:
        return "at" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


# Programs that remap keys send them on from a keyboard of their own. When an
# injector is there too, its keys may come back through that one.
REMAPPER_NAMES = ("virtual", "keyd", "kanata", "kmonad", "xremap", "evremap", "input-remapper")


def _is_remapper(dev) -> bool:
    name = str(getattr(dev, "name", "") or "").lower()
    return any(n in name for n in REMAPPER_NAMES)


_SHIFTS = {42, 54}
_CTRLS = {29, 97}
_CHORD_MODS = _CTRLS | {56, 100, 125, 126}      # Ctrl, Alt, Super
_LETTERS = {*range(16, 26), *range(30, 39), *range(44, 51)}
_CAPS = 58      # for many people a BackSpace, Escape or Ctrl
_F_KEYS = {*range(59, 69), 87, 88, *range(183, 195)}        # F1 to F24
# Keys that change no text and move no cursor. Any other key counts as
# editing, unknown ones too: that only costs corrections.
_HARMLESS = {
    69, 70,                                     # Num, Scroll Lock
    99, 119, 127, 133, 464,                     # Print Screen, Pause, Menu, Copy, Fn
    113, 114, 115, 248,                         # mute, volume, microphone mute
    163, 164, 165, 166, 167, 168, 200, 201, 207, 208,   # media
    116, 142, 143, 152,                         # power, sleep, wake, lock
    224, 225, 227, 228, 229, 230, 236, 237, 238, 246, 247,  # brightness, display, radio
}


def key_kind(code: int, held: set[int], is_hotkey: bool) -> str | None:
    """What a key going down with `held` says about the user's text (see
    activity.py): "typed", "chord", "other", or None for nothing."""
    if code in _SHIFTS | _CHORD_MODS:
        return None
    if code in _HARMLESS or is_hotkey:
        return "other"
    if code in _LETTERS and held & _CTRLS and not held & (_CHORD_MODS - _CTRLS | _SHIFTS):
        return "typed"      # Ctrl+V: an app's, hardly a desktop's shortcut
    return "chord" if held & _CHORD_MODS or code in _F_KEYS or code == _CAPS else "typed"


class _Combo:
    """Key events → hotkey edges, shared by every keyboard's reader thread.

    A press fires when the key goes down with its modifiers held on the same
    keyboard (debounced): a modifier held on one device and a key another
    device sends (synthetic input) are not a chord. The release fires when
    that same key comes up on that keyboard — only after a press that
    fired, whatever happened to the modifiers meanwhile — or when that
    keyboard goes away with the key still down.
    """

    _UP, _DOWN = 0, 1   # evdev key values; 2 is autorepeat, ignored

    def __init__(self, key_code: int, required: list[set[int]]):
        self._key = key_code
        self._required = required
        self._pressed: dict[object, set[int]] = {}
        self._last_press = float("-inf")
        self._fired = False
        self._fired_by: object = None
        self._all.add(self)

    # Every listener sees every hotkey's keys: none of them is typing.
    _all: ClassVar[weakref.WeakSet[_Combo]] = weakref.WeakSet()

    def matches(self, code: int, held: set[int]) -> bool:
        return code == self._key and all(group & held for group in self._required)

    def kind(self, code: int, value: int, device: object = None) -> str | None:
        """key_kind of the event just fed."""
        if value != self._DOWN:
            return None
        held = self._pressed.get(device, set())
        return key_kind(code, held, any(c.matches(code, held) for c in list(self._all)))

    def feed(self, code: int, value: int, now: float, device: object = None) -> str | None:
        pressed = self._pressed.setdefault(device, set())
        if value == self._DOWN:
            pressed.add(code)
            if (self.matches(code, pressed)
                    and now - self._last_press >= DEBOUNCE_SECS):
                self._last_press = now
                self._fired = True
                self._fired_by = device
                return "press"
        elif value == self._UP:
            pressed.discard(code)
            if code == self._key and self._fired and self._fired_by == device:
                self._fired = False
                self._fired_by = None
                return "release"
        return None

    def clear_pressed(self, device: object = None) -> str | None:
        """A keyboard disconnected (None: all of them): drop its held keys.
        "release" when it held the key of the press that fired — it will
        never send that key-up, and push-to-talk must not record on."""
        if device is None:
            self._pressed.clear()
        else:
            self._pressed.pop(device, None)
        if self._fired and (device is None or self._fired_by == device):
            self._fired = False
            self._fired_by = None
            return "release"
        return None


def _device_sig(path: Path) -> tuple[int, int, int] | None:
    """Signature for /dev/input/event* that changes on replug or udev ACL change."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_rdev, st.st_ctime_ns)


class EvdevHotkey:
    """Hotkey detection via Linux evdev (needs read access to /dev/input)."""

    name = "evdev"
    _RESCAN_SECS = 2.0

    def __init__(self, *, rescan_secs: float | None = None, input_dir: Path | None = None):
        self._rescan_secs = self._RESCAN_SECS if rescan_secs is None else rescan_secs
        self._input_dir = Path("/dev/input") if input_dir is None else input_dir
        self._dev_lock = threading.Lock()
        self._watched: dict[str, threading.Thread] = {}
        self._injectors: set[str] = set()   # their device nodes

    @property
    def _threads(self) -> list[threading.Thread]:
        with self._dev_lock:
            return list(self._watched.values())

    def can_read(self) -> bool:
        """probe().ok, cheap enough for a check that runs all the time."""
        try:
            import evdev  # noqa: F401
        except ImportError:
            return False
        nodes = list(self._input_dir.glob("event*"))
        readable = [path for path in nodes if os.access(path, os.R_OK)]
        return bool(readable) and (readable == nodes or any(map(_may_be_a_keyboard, readable)))

    def probe(self) -> ProbeResult:
        try:
            import evdev  # noqa: F401
        except ImportError:
            from voiceio.platform import desktop_dep_hint
            return ProbeResult(ok=False, reason="evdev package not installed",
                               fix_hint=desktop_dep_hint("evdev"))

        # OK if any keyboard is readable. A per-device ACL (udev `uaccess`)
        # grants keyboards only, so the first node being unreadable proves
        # nothing, and nor does a gamepad everyone may read.
        denied = readable = False
        for path in sorted(self._input_dir.glob("event*")):
            try:
                with open(path, "rb"):
                    readable = True
                if _may_be_a_keyboard(path):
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
        if readable:    # nothing is refused: the keyboard is away, start() waits for it
            return ProbeResult(ok=True)
        return ProbeResult(ok=False, reason="No input devices found")

    def start(self, combo: str, on_trigger: Callable[[], None],
              on_release: Callable[[], None] | None = None) -> None:
        import evdev
        from evdev import ecodes

        from voiceio.hotkeys import x11_keys

        MODIFIER_MAP = {
            "super": {ecodes.KEY_LEFTMETA, ecodes.KEY_RIGHTMETA},
            "ctrl": {ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL},
            "alt": {ecodes.KEY_LEFTALT, ecodes.KEY_RIGHTALT},
            "shift": {ecodes.KEY_LEFTSHIFT, ecodes.KEY_RIGHTSHIFT},
        }

        parts = normalize(combo).split("+")
        unknown = [mod for mod in parts[:-1] if mod not in MODIFIER_MAP]
        key_code = getattr(ecodes, f"KEY_{_NAMED_KEYS.get(parts[-1], parts[-1].upper())}", None)
        if unknown or key_code is None:
            raise ValueError(f"Unknown key: {(unknown or parts)[-1]}")
        required_mods = {code for mod in parts[:-1] for code in MODIFIER_MAP[mod]}

        def _try_open_keyboard(path: Path):
            self._injectors.discard(str(path))      # the node may be another device now
            try:
                dev = evdev.InputDevice(str(path))
            except (PermissionError, OSError):
                return None
            if _is_injector(dev):
                self._injectors.add(str(path))
                log.info("Evdev: ignoring %s (%s): a keystroke injector, not a keyboard",
                         path, getattr(dev, "name", "?"))
                try:
                    dev.close()
                except OSError:
                    pass
                return None
            try:
                caps = dev.capabilities(verbose=False)
                if ecodes.EV_KEY in caps:
                    keys = caps[ecodes.EV_KEY]
                    if ecodes.KEY_A in keys and ecodes.KEY_Z in keys:
                        return dev
            except OSError:
                pass
            try:
                dev.close()
            except OSError:
                pass
            return None

        self._stop_event = threading.Event()
        wake_r, wake_w = os.pipe()
        self._wake_r: int | None = wake_r
        self._wake_w: int | None = wake_w
        combo_state = _Combo(key_code, [codes for codes in MODIFIER_MAP.values()
                                        if codes & required_mods])
        lock = threading.Lock()
        dev_lock = threading.Lock()
        watched: dict[str, threading.Thread] = {}
        ignored: dict[str, tuple[int, int, int]] = {}
        self._watched = watched
        self._dev_lock = dev_lock

        # Edges are handled on a thread of their own, in order, stamped with
        # when the key event arrived: a start that takes a second (a cold
        # mic) must not keep the reader from seeing the key come up, nor
        # make a 50 ms tap look like a hold.
        edges: queue.Queue = queue.Queue()
        self._edges = edges
        press_at = _accepts_at(on_trigger)
        release_at = on_release is not None and _accepts_at(on_release)

        def dispatch_loop() -> None:
            while True:
                item = edges.get()
                if item is None:
                    return
                edge, at = item
                try:
                    if edge == "press":
                        on_trigger(at=at) if press_at else on_trigger()
                    elif on_release is not None:
                        on_release(at=at) if release_at else on_release()
                except Exception:
                    log.exception("Hotkey %s handler failed", edge)

        self._dispatch_thread = threading.Thread(target=dispatch_loop, daemon=True,
                                                 name="evdev-hotkey")
        self._dispatch_thread.start()

        def emit(edge: str | None, at: float) -> None:
            if edge == "press" or (edge == "release" and on_release is not None):
                edges.put((edge, at))

        def read_device(path_str: str, dev: evdev.InputDevice) -> None:
            remapper = _is_remapper(dev)
            stamp, nth = None, 0
            try:
                while not self._stop_event.is_set():
                    ready, _, _ = select.select([dev.fd, wake_r], [], [])
                    if wake_r in ready or self._stop_event.is_set():
                        break
                    for event in dev.read():
                        if event.type != ecodes.EV_KEY:
                            continue
                        now = time.monotonic()
                        with lock:
                            edge = combo_state.feed(event.code, event.value, now, path_str)
                            kind = combo_state.kind(event.code, event.value, path_str)
                        # Keys of one report share a time: count them.
                        nth = nth + 1 if stamp == (event.sec, event.usec) else 0
                        stamp = (event.sec, event.usec)
                        if kind and not (remapper and self._injectors):
                            press = (path_str, *stamp, nth)
                            if kind == "other":
                                activity.note_other(press)
                            else:
                                activity.note_key(now, press, chord=kind == "chord")
                        emit(edge, now)
            except (OSError, ValueError):
                if not self._stop_event.is_set():
                    log.info("Evdev keyboard disconnected: %s", path_str)
                    with lock:
                        edge = combo_state.clear_pressed(path_str)
                    emit(edge, time.monotonic())
            finally:
                try:
                    dev.close()
                except OSError:
                    pass
                with dev_lock:
                    if watched.get(path_str) is threading.current_thread():
                        watched.pop(path_str, None)

        def scan_devices(*, initial: bool = False) -> int:
            added = 0
            current_paths: set[str] = set()
            for path in sorted(self._input_dir.glob("event*")):
                path_str = str(path)
                current_paths.add(path_str)
                sig = _device_sig(path)
                with dev_lock:
                    if path_str in watched:
                        continue
                    if sig is not None and ignored.get(path_str) == sig:
                        continue
                dev = _try_open_keyboard(path)
                if dev is None:
                    if sig is not None:
                        with dev_lock:
                            ignored[path_str] = sig
                    continue
                with dev_lock:
                    if self._stop_event.is_set() or path_str in watched:
                        try:
                            dev.close()
                        except OSError:
                            pass
                        continue
                    ignored.pop(path_str, None)
                    t = threading.Thread(target=read_device, args=(path_str, dev), daemon=True)
                    watched[path_str] = t
                    t.start()
                    added += 1
                    if not initial:
                        log.info("Evdev hotplug: attached keyboard %s (%s)",
                                 path_str, getattr(dev, "name", "unknown"))
            self._injectors.intersection_update(current_paths)
            with dev_lock:
                for stale in list(ignored):
                    if stale not in current_paths:
                        ignored.pop(stale, None)
            return added

        initial_count = scan_devices(initial=True)
        if initial_count == 0:
            if self._rescan_secs <= 0:
                self.stop()
                raise SystemProblem("No keyboard devices accessible")
            # A KVM switch points elsewhere, a Bluetooth keyboard sleeps: the
            # rescan attaches it when it comes back.
            log.warning("No keyboard found yet; waiting for one")

        def rescan_loop() -> None:
            while not self._stop_event.wait(self._rescan_secs):
                try:
                    scan_devices(initial=False)
                except Exception:
                    log.debug("Evdev rescan failed", exc_info=True)

        self._rescan_thread: threading.Thread | None = None
        if self._rescan_secs > 0:
            rt = threading.Thread(target=rescan_loop, daemon=True, name="evdev-hotplug")
            rt.start()
            self._rescan_thread = rt

        from voiceio.platform import detect
        if detect().is_x11:     # keys are seen here, clicks only there
            x11_keys.follow(self, combo, keys=False)

        log.info("Evdev hotkey listener started on %d keyboards", initial_count)

    def stop(self) -> None:
        from voiceio.hotkeys import x11_keys
        x11_keys.unfollow(self)
        stop_event = getattr(self, "_stop_event", None)
        if stop_event is not None:
            stop_event.set()
        rescan_thread = getattr(self, "_rescan_thread", None)
        if rescan_thread is not None:
            rescan_thread.join(timeout=1.0)
            self._rescan_thread = None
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
        dev_lock = getattr(self, "_dev_lock", None)
        watched = getattr(self, "_watched", None)
        if dev_lock is not None and watched is not None:
            with dev_lock:
                threads = list(watched.values())
                watched.clear()
            for t in threads:
                t.join(timeout=1.0)
        edges = getattr(self, "_edges", None)
        if edges is not None:
            self._edges = None
            edges.put(None)
            dispatch = getattr(self, "_dispatch_thread", None)
            if dispatch is not None and dispatch is not threading.current_thread():
                dispatch.join(timeout=1.0)
        wake_r = getattr(self, "_wake_r", None)
        if wake_r is not None:
            self._wake_r = None
            try:
                os.close(wake_r)
            except OSError:
                pass
