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
_KEYSYMS = {"escape": "Escape", "esc": "Escape", "pause": "Pause", "insert": "Insert",
            "scroll_lock": "Scroll_Lock", "print_screen": "Print", "space": "space"}


def _has(name: str, names: tuple[str, ...]) -> bool:
    return any(n in name.lower() for n in names)


class X11Keys:
    """Watches one X server on a connection and a thread of its own.

    `combos` gives voiceio's current hotkeys ("ctrl+alt+v"): not typing."""

    def __init__(self, combos: Callable[[], list[str]]):
        self._combos = combos
        self._held: dict[int, set[int]] = {}
        self._names: dict[int, str] = {}
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Raises when the server can't be asked."""
        from Xlib import display
        from Xlib.ext import ge, xinput
        from Xlib.protocol import rq

        self._x = display.Display()
        try:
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
            self._kinds = {xinput.RawKeyPress: self._key_down, xinput.RawKeyRelease: self._key_up,
                           xinput.RawButtonPress: self._button}
            for event in self._kinds:
                self._x.ge_add_event_data(info.major_opcode, event, raw)
            self._opcode = info.major_opcode
            self._x.screen().root.xinput_select_events([(
                xinput.AllMasterDevices,
                xinput.RawKeyPressMask | xinput.RawKeyReleaseMask | xinput.RawButtonPressMask)])
            self._x.sync()
        except Exception:
            self._x.close()
            raise
        self._wake_r, self._wake_w = os.pipe()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="x11-keys")
        self._thread.start()

    def stop(self) -> None:
        if self._thread is None:
            return
        os.write(self._wake_w, b"\0")
        if self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._thread = None

    def _loop(self) -> None:
        from Xlib.ext.ge import GenericEventCode
        try:
            while True:
                while self._x.pending_events():
                    event = self._x.next_event()
                    if (event.type == GenericEventCode and event.extension == self._opcode
                            and event.evtype in self._kinds):
                        self._kinds[event.evtype](event.data.detail, event.data.sourceid)
                if self._wake_r in select.select([self._x, self._wake_r], [], [])[0]:
                    return
        except Exception:   # noqa: BLE001 — the server went away
            log.debug("X11 key watcher ended", exc_info=True)
        finally:
            for close in (self._x.close, lambda: os.close(self._wake_r), lambda: os.close(self._wake_w)):
                try:
                    close()
                except Exception:   # noqa: BLE001
                    pass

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
        from Xlib import XK
        for combo in self._combos():
            *mods, key = combo.lower().split("+")
            keysym = XK.string_to_keysym(_KEYSYMS.get(key, key.upper() if key[1:].isdigit() else key))
            if (keysym and code == self._x.keysym_to_keycode(keysym) - _KEYCODE_OFFSET
                    and all(_MODIFIERS[m] & held for m in mods)):
                return True
        return False

    def _key_down(self, keycode: int, device: int) -> None:
        code, held = keycode - _KEYCODE_OFFSET, self._held.setdefault(device, set())
        if code in held or self._by_a_program(device):
            return      # autorepeat, or not the user
        held.add(code)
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
            activity.note_key(time.monotonic(), object(), chord=True)
