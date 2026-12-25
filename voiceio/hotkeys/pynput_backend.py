"""Pynput hotkey backend for X11 and macOS."""
from __future__ import annotations

import logging
import queue
import sys
import threading
import time
from typing import Callable, ClassVar

from voiceio.backends import ProbeResult
from voiceio.hotkeys import activity, x11_keys
from voiceio.hotkeys.base import DEBOUNCE_SECS
from voiceio.hotkeys.combo import normalize
from voiceio.hotkeys.evdev import _accepts_at
from voiceio.safelog import SystemProblem

log = logging.getLogger(__name__)

_AUTOREPEAT_SECS = 0.05

# pynput's macOS listener reads the keyboard layout through Text Input Sources
# as its thread starts, and HIToolbox aborts the process when two threads do
# that at once (the dictation, TTS and cancel keys each have a listener, and
# macos_keys.paste() reads the layout too). Every TIS read holds this lock.
TIS_LOCK = threading.Lock()
_READY_TIMEOUT_SECS = 5.0
_ALIVE_POLL_SECS = 0.05


def _start_one_at_a_time(listener) -> threading.Thread:
    """Start a pynput listener only once the one before it is ready.

    The lock stays held until this listener is ready or its thread has ended,
    however long that takes, so a slow layout read never overlaps the next
    listener's. The caller waits at most _READY_TIMEOUT_SECS; after that the
    start goes on in the background, on the thread returned.
    """
    def start() -> None:
        with TIS_LOCK:
            listener.start()
            _wait_ready_or_ended(listener)

    starter = threading.Thread(target=start, daemon=True, name="pynput-start")
    starter.start()
    starter.join(_READY_TIMEOUT_SECS)
    if starter.is_alive():
        log.warning("Pynput hotkey listener not ready after %.0fs, still starting",
                    _READY_TIMEOUT_SECS)
    return starter


def _wait_ready_or_ended(listener) -> None:
    # wait() has no timeout, and a listener whose thread failed is never ready.
    ready = threading.Event()

    def wait() -> None:
        listener.wait()
        ready.set()

    threading.Thread(target=wait, daemon=True, name="pynput-ready").start()
    while not ready.wait(_ALIVE_POLL_SECS) and listener.is_alive():
        pass


NO_ACCESSIBILITY = "macOS Accessibility permission not granted"
MACOS_PERMISSION_HINT = (
    "System Settings → Privacy & Security: under Accessibility and under Input Monitoring, "
    "turn on the program that runs voiceio: your terminal, or voiceio.app for the background "
    "service ('voiceio doctor' shows what the app is missing)."
)


def _check_macos_accessibility() -> bool:
    """Check if the current process has macOS Accessibility permission."""
    try:
        from ApplicationServices import AXIsProcessTrusted
    except ImportError:
        # Can't verify — assume it's fine and let pynput fail later
        return True
    return bool(AXIsProcessTrusted())


def _position(key):
    """macOS: a character key as its key code. With modifiers held, the
    character that comes with it is another one (Option+V is "√") or none."""
    vk = getattr(key, "vk", None)
    return key if vk is None else vk


def _lower(key):
    """X11: the key without Shift, which turns the V of Ctrl+Shift+V into "V"."""
    char = getattr(key, "char", None)
    return key if not char or char == char.lower() else type(key).from_char(char.lower())


def _mac_listener(base: type) -> type:
    """pynput's listener, with its event tap kept: pynput drops the handle,
    and when macOS refuses the tap, it ends its thread without a word. It
    doesn't see voiceio's own typing: a typed "v" would let go of a held V."""
    class MacListener(base):
        tap = None
        refused = False

        def _run(self):
            self._log.setLevel(logging.ERROR)   # voiceio says itself what isn't permitted
            super()._run()

        def _handle_message(self, proxy, kind, event, *rest):
            from Quartz import CGEventGetIntegerValueField, kCGEventSourceUserData

            from voiceio.typers.macos_keys import OURS
            if CGEventGetIntegerValueField(event, kCGEventSourceUserData) != OURS:
                super()._handle_message(proxy, kind, event, *rest)

        def _create_event_tap(self):
            self.tap = super()._create_event_tap()
            self.refused = self.tap is None
            return self.tap

    return MacListener


def restart_dead_listeners() -> None:
    """For the watchdog: macOS switches a listener off when it answers too
    slowly, and pynput neither notices nor turns it back on. One that works is
    started anew too when another keyboard layout moved its key."""
    if sys.platform == "darwin":
        for hotkey in list(PynputHotkey._started):
            if hotkey.is_listening():
                hotkey._told = False
                if hotkey.key_moved():
                    log.info("Another keyboard layout, looking for the shortcut's key again")
                    hotkey.restart()
            else:
                if not hotkey._told:
                    log.warning("The keyboard listener stopped, starting it again")
                hotkey.restart()


class _Handlers:
    """Runs the hotkey's handlers in order on a thread of their own, with the
    time the key moved. A start can take seconds (a cold microphone), and the
    listener's callback has to return at once."""

    def __init__(self, on_trigger: Callable[[], None], on_release: Callable[[], None] | None):
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._calls = {"press": on_trigger, "release": on_release}
        self._thread = threading.Thread(target=self._loop, daemon=True, name="pynput-hotkey")
        self._thread.start()

    def put(self, edge: str, at: float) -> None:
        self._queue.put((edge, at))

    def _loop(self) -> None:
        while (item := self._queue.get()) is not None:
            edge, at = item
            call = self._calls[edge]
            try:
                if call is not None:
                    call(at=at) if _accepts_at(call) else call()
            except Exception:
                log.exception("Hotkey %s handler failed", edge)

    def stop(self) -> None:
        self._queue.put(None)
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)


# Keys that change no text and move no cursor (see activity.py).
_HARMLESS = ("caps_lock", "media_play_pause", "media_volume_mute", "media_volume_down",
             "media_volume_up", "media_previous", "media_next", "media_eject")


class PynputHotkey:
    """Hotkey detection via pynput (X11 + macOS)."""

    name = "pynput"
    # Every listener sees every key: the oldest one alive reports the user's, and
    # knows all of voiceio's hotkeys, (target, groups of modifiers) each.
    _started: ClassVar[list[PynputHotkey]] = []
    _combo: tuple = (None, ())
    _told = False       # the user knows that this one can't listen

    def _report_key(self, key, pressed_mods: set, groups: dict) -> None:
        """Tell activity.py about a key the user pressed. macOS only: there
        pynput says which keys a program typed (X11: x11_keys.py)."""
        reporter = next((hk for hk in list(self._started) if hk._listener.is_alive()), None)
        if reporter is not self:
            return
        if any(_position(key) == target and all(group & pressed_mods for group in mods)
               for target, mods in (hk._combo for hk in list(self._started))):
            activity.note_other(object())
            return
        if any(key in group for group in groups.values()):
            return
        held = {name for name, group in groups.items() if group & pressed_mods}
        name = getattr(key, "name", None) or ""
        if name in _HARMLESS:
            activity.note_other(object())
            return
        char = getattr(key, "char", None) or ""
        app_shortcut = len(char) == 1 and char.isalpha() and held in ({"super"}, {"ctrl"})
        f_key = name[:1] == "f" and name[1:].isdigit()
        activity.note_key(time.monotonic(), object(),
                          chord=(bool(held - {"shift"}) or f_key) and not app_shortcut)

    def probe(self) -> ProbeResult:
        try:
            import pynput  # noqa: F401
        except ImportError:
            from voiceio.platform import desktop_dep_hint
            return ProbeResult(ok=False, reason="pynput package not installed",
                               fix_hint=desktop_dep_hint("pynput"))

        import os
        import sys
        session = os.environ.get("XDG_SESSION_TYPE", "")
        if session == "wayland":
            return ProbeResult(ok=False, reason="pynput does not work on Wayland",
                               fix_hint="Use evdev or socket backend instead.")

        if sys.platform == "darwin":
            if not _check_macos_accessibility():
                return ProbeResult(
                    ok=False, reason=NO_ACCESSIBILITY, fix_hint=MACOS_PERMISSION_HINT,
                )

        return ProbeResult(ok=True)

    def start(self, combo: str, on_trigger: Callable[[], None],
              on_release: Callable[[], None] | None = None) -> None:
        from pynput import keyboard

        self._args = (combo, on_trigger, on_release)
        MOD_MAP = {
            "super": {keyboard.Key.cmd, keyboard.Key.cmd_l, keyboard.Key.cmd_r},
            "ctrl": {keyboard.Key.ctrl, keyboard.Key.ctrl_l, keyboard.Key.ctrl_r},
            "alt": {keyboard.Key.alt, keyboard.Key.alt_l, keyboard.Key.alt_r},
            "shift": {keyboard.Key.shift, keyboard.Key.shift_l, keyboard.Key.shift_r},
        }

        combo = normalize(combo)
        *required_mods, key_name = combo.split("+")
        mac = sys.platform == "darwin"
        plain = _position if mac else _lower
        if len(key_name) != 1:
            target_key = getattr(keyboard.Key, {"escape": "esc", "super": "cmd"}.get(key_name, key_name), None)
        elif mac:
            from voiceio.typers import macos_keys
            target_key = macos_keys.key_code(key_name)
        else:
            target_key = keyboard.KeyCode.from_char(key_name)
        if target_key is None or not set(required_mods) <= set(MOD_MAP):
            raise SystemProblem(f"The shortcut {combo} has a key voiceio doesn't know. "
                                "Pick another: voiceio setup")

        self._combo = (target_key, [MOD_MAP[m] for m in required_mods])
        pressed_mods: set = set()
        last_trigger = [0.0]
        # X11 autorepeat may report a held key as release+press pairs: a
        # release counts only once no press follows within _AUTOREPEAT_SECS.
        down = [False]
        fired = [False]
        stopped = [False]
        up_at = [0.0]
        pending: list[threading.Timer | None] = [None]
        lock = threading.RLock()

        def released() -> None:
            with lock:
                if stopped[0] or pending[0] is None:   # stopped, or cancelled by a press meanwhile
                    return
                pending[0] = None
                down[0] = False
                if fired[0]:
                    fired[0] = False
                    handlers.put("release", up_at[0])

        def on_press(key, injected=None):   # pynput before 1.8 does not say
            with lock:
                if stopped[0]:
                    return
                _on_press(plain(key))
                if mac and injected is False:
                    self._report_key(key, pressed_mods, MOD_MAP)

        def _on_press(key):
            for mod_keys in MOD_MAP.values():
                if key in mod_keys:
                    pressed_mods.add(key)
            if key != target_key:
                return
            if pending[0] is not None:
                pending[0].cancel()
                pending[0] = None
                return
            if down[0]:
                return
            down[0] = True
            for mod_name in required_mods:
                if not (MOD_MAP[mod_name] & pressed_mods):
                    return
            now = time.monotonic()
            if now - last_trigger[0] >= DEBOUNCE_SECS:
                last_trigger[0] = now
                fired[0] = True
                handlers.put("press", now)

        def on_release_key(key):
            with lock:
                if stopped[0]:
                    return
                _on_release_key(plain(key))

        def _on_release_key(key):
            for mod_keys in MOD_MAP.values():
                if key in mod_keys:
                    pressed_mods.discard(key)
            if key == target_key and down[0] and pending[0] is None:
                up_at[0] = time.monotonic()
                pending[0] = threading.Timer(_AUTOREPEAT_SECS, released)
                pending[0].daemon = True
                pending[0].start()

        def cancel_pending() -> bool:
            """True when a press is out whose release will now never come."""
            with lock:
                held = fired[0]
                stopped[0] = True
                timer, pending[0] = pending[0], None
                if timer is not None:
                    timer.cancel()
                down[0] = False
                fired[0] = False
                return held

        handlers = self._handlers = _Handlers(on_trigger, on_release)
        self._cancel_pending = cancel_pending
        self._held = lambda: fired[0]
        listener = _mac_listener(keyboard.Listener) if mac else keyboard.Listener
        self._listener = listener(on_press=on_press, on_release=on_release_key)
        self._started.append(self)
        if sys.platform == "linux":
            x11_keys.follow(self, combo)
        self._starter = _start_one_at_a_time(self._listener)
        if getattr(self._listener, "refused", False):
            self.stop()
            raise SystemProblem(f"macOS doesn't let voiceio listen for {combo}. {MACOS_PERMISSION_HINT}")
        log.info("Pynput hotkey listener started")

    def is_listening(self) -> bool:
        """macOS: the listener runs, or is still starting, and macOS sends it keys."""
        if self._starter.is_alive():
            return True
        if not self._listener.is_alive():
            return False
        if self._listener.tap is None:      # a pynput that makes it elsewhere
            return True
        from Quartz import CGEventTapIsEnabled
        return bool(CGEventTapIsEnabled(self._listener.tap))

    def key_moved(self) -> bool:
        """macOS: the layout in use now has the shortcut's character on another
        key. Not asked while the shortcut is held."""
        name = normalize(self._args[0]).split("+")[-1]
        if len(name) != 1 or self._starter.is_alive() or self._held():
            return False
        from voiceio.typers import macos_keys
        return macos_keys.key_code(name, guess=False) not in (None, self._combo[0])

    def restart(self) -> None:
        if self._cancel_pending():
            self._handlers.put("release", time.monotonic())
        self.stop()
        try:
            self.start(*self._args)
        except SystemProblem as e:
            if not self._told:
                self._told = True
                log.error("%s", e)
                from voiceio import feedback
                feedback.notify("VoiceIO: your shortcut stopped working",
                                "macOS doesn't let voiceio see the keyboard. Look in System Settings → "
                                "Privacy & Security, under Accessibility and Input Monitoring.", urgent=True)
        finally:
            if self not in self._started:
                self._started.append(self)      # so the next check tries again

    def stop(self) -> None:
        if self in self._started:
            self._started.remove(self)
        x11_keys.unfollow(self)
        if hasattr(self, "_listener"):
            self._listener.stop()
        cancel = getattr(self, "_cancel_pending", None)
        if cancel is not None:
            cancel()
            self._handlers.stop()
