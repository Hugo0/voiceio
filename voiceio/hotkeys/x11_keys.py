"""The user's own keys and clicks on X11, for activity.py.

pynput's listener can't tell a key from one that xdotool typed. XInput2's raw
events can: they name the device, and what programs type comes from the
server's XTEST devices. They also carry mouse buttons. Only which device and
which kind of key is looked at; nothing is stored or logged.
"""
from __future__ import annotations

import logging
import os
import select
import threading
import time
from typing import Callable

from voiceio.hotkeys import activity
from voiceio.hotkeys.evdev import INJECTOR_NAMES, REMAPPER_NAMES, key_kind

log = logging.getLogger(__name__)

# X keycodes are the kernel's plus 8, with every input driver Xorg has on Linux.
_KEYCODE_OFFSET = 8
_WHEEL = range(4, 8)
_MODIFIERS = {"super": {125, 126}, "ctrl": {29, 97}, "alt": {56, 100}, "shift": {42, 54}}
_ALTGR, _LEVEL3_SHIFT = 100, 0xfe03
_KEYSYMS = {"escape": "Escape", "esc": "Escape", "pause": "Pause", "insert": "Insert",
            "scroll_lock": "Scroll_Lock", "print_screen": "Print", "space": "space"}


def _keysym(key: str) -> int:
    if len(key) == 1:       # "|" has a name of its own ("bar"), but every character a number
        return ord(key) if ord(key) < 0x100 else 0x1000000 | ord(key)
    from Xlib import XK
    return XK.string_to_keysym(_KEYSYMS.get(key, key.upper() if key[1:].isdigit() else key))


# One watcher for all hotkey listeners of the process, while any runs.
_shared: X11Keys | None = None
_users: dict[object, str] = {}


def follow(listener: object, combo: str, *, keys: bool = True) -> None:
    """Watch while `listener` runs, whose hotkey is `combo`. `keys` False:
    clicks only, the listener reports keys itself (evdev)."""
    global _shared
    _users[listener] = combo
    if _shared is None:
        _shared = X11Keys(lambda: list(_users.values()), keys=keys)
        _shared.start()


def unfollow(listener: object) -> None:
    global _shared
    if _users.pop(listener, None) is not None and not _users and _shared is not None:
        watcher, _shared = _shared, None
        watcher.stop()


def _has(name: str, names: tuple[str, ...]) -> bool:
    return any(n in name.lower() for n in names)


class X11Keys:
    """Watches one X server on a connection and a thread of its own.

    `combos` gives voiceio's current hotkeys ("ctrl+alt+v"): not typing."""

    def __init__(self, combos: Callable[[], list[str]], *, keys: bool = True):
        self._combos = combos
        self._keys = keys
        self._held: dict[int, set[int]] = {}
        self._names: dict[int, str] = {}
        self._thread: threading.Thread | None = None
        self.ready = threading.Event()

    def start(self) -> None:
        """Returns at once: a server that doesn't answer holds up only the
        watcher's own thread."""
        self._wake_r, self._wake_w = os.pipe()
        self._thread = threading.Thread(target=self._run, daemon=True, name="x11-keys")
        self._thread.start()

    def stop(self) -> None:
        thread, self._thread = self._thread, None
        if thread is None:
            return
        os.write(self._wake_w, b"\0")
        thread.join(timeout=1.0)
        if not thread.is_alive():       # else it still waits on them
            os.close(self._wake_r)
            os.close(self._wake_w)

    def _run(self) -> None:
        # Only corrections are less careful without the watcher.
        try:
            from Xlib import display
            self._x = display.Display()
        except Exception:   # noqa: BLE001
            log.debug("Not watching the user's own keys: no X server", exc_info=True)
            return
        try:
            self._select_events()
            self.ready.set()
            self._loop()
        except Exception:   # noqa: BLE001 — no XInput2, or the server went away
            log.debug("Not watching the user's own keys any more", exc_info=True)
        finally:
            try:
                self._x.close()
            except Exception:   # noqa: BLE001
                pass

    def _select_events(self) -> None:
        from Xlib.ext import ge, xinput
        from Xlib.protocol import rq

        info = self._x.query_extension(xinput.extname)
        if info is None or not self._x.has_extension(ge.extname):
            raise RuntimeError("no XInput2")
        # 2.1 names the source device and reports keys during grabs.
        version = xinput.XIQueryVersion(
            display=self._x.display, opcode=info.major_opcode, major_version=2, minor_version=2)
        if (version.major_version, version.minor_version) < (2, 1):
            raise RuntimeError("XInput older than 2.1")
        raw = rq.Struct(
            rq.Card16("deviceid"), rq.Card32("time"), rq.Card32("detail"),
            rq.Card16("sourceid"), rq.Card16("valuators_len"), rq.Card32("flags"), rq.Pad(4))
        self._opcode = info.major_opcode
        self._kinds = {xinput.RawKeyPress: self._key_down, xinput.RawKeyRelease: self._key_up,
                       xinput.RawButtonPress: self._button}
        for event in self._kinds:
            self._x.ge_add_event_data(self._opcode, event, raw)
        self._x.screen().root.xinput_select_events([(
            xinput.AllMasterDevices,
            xinput.RawButtonPressMask
            | (xinput.RawKeyPressMask | xinput.RawKeyReleaseMask if self._keys else 0))])
        self._x.sync()

    def _loop(self) -> None:
        from Xlib import X
        from Xlib.ext.ge import GenericEventCode
        while True:
            while self._x.pending_events():
                event = self._x.next_event()
                if (event.type == GenericEventCode and event.extension == self._opcode
                        and event.evtype in self._kinds):
                    self._kinds[event.evtype](event.data.detail, event.data.sourceid)
                elif event.type == X.MappingNotify:     # another keyboard layout
                    self._x.refresh_keyboard_mapping(event)
            if self._wake_r in select.select([self._x, self._wake_r], [], [])[0]:
                return

    def _name(self, device: int) -> str:
        if device not in self._names:
            from Xlib.ext import xinput
            infos = self._x.xinput_query_device(xinput.AllDevices).devices
            self._names = {d.deviceid: str(d.name) for d in infos}
        return self._names.get(device, "")

    def _by_a_program(self, device: int) -> bool:
        name = self._name(device)
        return ("XTEST" in name or _has(name, INJECTOR_NAMES)
                or _has(name, REMAPPER_NAMES) and "Virtual core" not in name
                and any(_has(n, INJECTOR_NAMES) for n in self._names.values()))

    def _is_hotkey(self, code: int, held: set[int]) -> bool:
        pressed = held
        if (_ALTGR in held and self._x.keycode_to_keysym(_ALTGR + _KEYCODE_OFFSET, 0)
                == _LEVEL3_SHIFT):
            held = held - {_ALTGR}      # AltGr+Q is a German "@", not Alt+Q
        for combo in self._combos():
            *mods, key = (part.strip() for part in combo.lower().split("+"))
            keysym = _keysym(key)
            if (keysym and code == self._x.keysym_to_keycode(keysym) - _KEYCODE_OFFSET
                    and self._gives(code, keysym, pressed)
                    and all(_MODIFIERS.get(m, set()) & held for m in mods)):
                return True
        return False

    def _gives(self, code: int, keysym: int, held: set[int]) -> bool:
        """Whether the key gives this symbol now: "|" is Shift+\\ on a US
        keyboard, AltGr+< on a German one. Shift+V still counts as "v"."""
        for column in (0, 2, 1, 3, 4, 5):       # two layouts, plain and with Shift; then AltGr
            if self._x.keycode_to_keysym(code + _KEYCODE_OFFSET, column) == keysym:
                return ((not column % 2 or bool(held & _MODIFIERS["shift"]))
                        and (column < 4 or _ALTGR in held))
        return False

    def _key_down(self, keycode: int, device: int) -> None:
        code, pressed = keycode - _KEYCODE_OFFSET, self._held.setdefault(device, set())
        if code in pressed or self._by_a_program(device):
            return      # autorepeat, or not the user
        pressed.add(code)
        held = set().union(*self._held.values())    # X adds up all keyboards
        kind = key_kind(code, held, self._is_hotkey(code, held))
        if kind == "other":
            activity.note_other(object())
        elif kind:
            activity.note_key(time.monotonic(), object(), chord=kind == "chord")

    def _key_up(self, keycode: int, device: int) -> None:
        self._held.get(device, set()).discard(keycode - _KEYCODE_OFFSET)

    def _button(self, button: int, device: int) -> None:
        # Undecided first, as a chord: it may be the button that runs a command.
        if button not in _WHEEL and not self._by_a_program(device):
            activity.note_click(time.monotonic(), self._depth())

    def _depth(self) -> int:
        """How far the mouse is from the nearest edge of the screen."""
        screen = self._x.screen()
        p = screen.root.query_pointer()
        return min(p.root_x, p.root_y, screen.width_in_pixels - p.root_x,
                   screen.height_in_pixels - p.root_y)
