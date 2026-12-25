"""Tests for USB/Bluetooth keyboard hotplug and disconnect recovery in EvdevHotkey."""
from __future__ import annotations

import errno
import itertools
import os
import sys
import threading
import types
from pathlib import Path
from unittest.mock import patch

from voiceio.hotkeys.evdev import EvdevHotkey


class _FakeEcodes:
    EV_KEY = 1
    KEY_LEFTMETA = 125
    KEY_RIGHTMETA = 126
    KEY_LEFTCTRL = 29
    KEY_RIGHTCTRL = 97
    KEY_LEFTALT = 56
    KEY_RIGHTALT = 100
    KEY_LEFTSHIFT = 42
    KEY_RIGHTSHIFT = 54
    KEY_SPACE = 57
    KEY_ESC = 1
    KEY_PAUSE = 119
    KEY_INSERT = 110
    KEY_SCROLLLOCK = 70
    KEY_SYSRQ = 99

    def __getattr__(self, name: str) -> int:
        if name.startswith("KEY_") and len(name) == 5:
            return 200 + ord(name[-1])
        if name.startswith("KEY_F") and name[5:].isdigit():
            return 300 + int(name[5:])
        raise AttributeError(name)


_ECODES = _FakeEcodes()


class _FakeEvent:
    _clock = itertools.count()

    def __init__(self, code: int, value: int, etype: int = _ECODES.EV_KEY):
        self.type = etype
        self.code = code
        self.value = value
        self.sec, self.usec = next(self._clock), 0


class _FakeDevice:
    """Pipe-backed fake evdev.InputDevice that supports select(), events, and disconnect."""

    def __init__(self, path: str, *, is_keyboard: bool = True, name: str = "Fake Keyboard"):
        self.path = path
        self.name = name
        self._is_keyboard = is_keyboard
        self._r, self._w = os.pipe()
        self.fd = self._r
        self._events: list[_FakeEvent] = []
        self._disconnected = False
        self._closed = False
        self._lock = threading.Lock()

    def capabilities(self, verbose: bool = False) -> dict[int, list[int]]:
        if self._is_keyboard:
            return {_ECODES.EV_KEY: [_ECODES.KEY_A, _ECODES.KEY_V, _ECODES.KEY_Z]}
        return {_ECODES.EV_KEY: [272]}  # mouse button only

    def push(self, *events: _FakeEvent) -> None:
        with self._lock:
            self._events.extend(events)
        os.write(self._w, b"x")

    def disconnect(self) -> None:
        with self._lock:
            self._disconnected = True
        os.write(self._w, b"!")

    def read(self) -> list[_FakeEvent]:
        try:
            os.read(self._r, 64)
        except OSError:
            pass
        with self._lock:
            if self._disconnected:
                raise OSError(errno.ENODEV, "No such device")
            out = list(self._events)
            self._events.clear()
            return out

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for fd in (self._r, self._w):
            try:
                os.close(fd)
            except OSError:
                pass


def _make_fake_evdev(registry: dict[str, _FakeDevice], open_counts: dict[str, int]):
    mod = types.ModuleType("evdev")
    mod.ecodes = _ECODES

    def _input_device(path: str):
        open_counts[path] = open_counts.get(path, 0) + 1
        dev = registry.get(path)
        if dev is None:
            raise FileNotFoundError(path)
        return dev

    mod.InputDevice = _input_device
    return mod


def test_evdev_hotplug_picks_up_new_and_replugged_keyboards(tmp_path: Path):
    ev0 = tmp_path / "event0"
    ev_mouse = tmp_path / "event1"
    ev0.write_text("kbd0")
    ev_mouse.write_text("mouse")

    dev0 = _FakeDevice(str(ev0), is_keyboard=True, name="Built-in Keyboard")
    mouse = _FakeDevice(str(ev_mouse), is_keyboard=False, name="USB Mouse")
    registry: dict[str, _FakeDevice] = {str(ev0): dev0, str(ev_mouse): mouse}
    open_counts: dict[str, int] = {}

    triggers = []
    releases = []
    triggered_ev = threading.Event()
    released_ev = threading.Event()

    def on_trigger():
        triggers.append(1)
        triggered_ev.set()

    def on_release():
        releases.append(1)
        released_ev.set()

    fake_evdev = _make_fake_evdev(registry, open_counts)
    hk = EvdevHotkey(rescan_secs=0.03, input_dir=tmp_path)

    with patch.dict(sys.modules, {"evdev": fake_evdev}):
        hk.start("ctrl+alt+v", on_trigger, on_release)
        try:
            # 1. Disconnect initial keyboard while ctrl is held (must clear stale mods)
            dev0.push(_FakeEvent(_ECODES.KEY_LEFTCTRL, 1))
            registry.pop(str(ev0), None)
            ev0.unlink()
            dev0.disconnect()

            # 2. Hot-plug a brand-new external USB keyboard on event7
            ev7 = tmp_path / "event7"
            ev7.write_text("usb-kbd")
            dev7 = _FakeDevice(str(ev7), is_keyboard=True, name="USB-HID Keyboard")
            registry[str(ev7)] = dev7

            # Wait for rescan to attach event7
            deadline = threading.Event()
            for _ in range(50):
                if open_counts.get(str(ev7), 0) > 0:
                    break
                deadline.wait(0.02)
            assert open_counts.get(str(ev7), 0) == 1

            # 3. Press & release ctrl+alt+v on the hot-plugged keyboard
            dev7.push(
                _FakeEvent(_ECODES.KEY_LEFTCTRL, 1),
                _FakeEvent(_ECODES.KEY_LEFTALT, 1),
                _FakeEvent(_ECODES.KEY_V, 1),
            )
            assert triggered_ev.wait(timeout=1.5), "Hot-plugged keyboard did not fire trigger"

            dev7.push(
                _FakeEvent(_ECODES.KEY_V, 0),
                _FakeEvent(_ECODES.KEY_LEFTALT, 0),
                _FakeEvent(_ECODES.KEY_LEFTCTRL, 0),
            )
            assert released_ev.wait(timeout=1.5), "Hot-plugged keyboard did not fire release"

            # 4. Non-keyboard mouse node was probed only once, not reopened every tick
            assert open_counts[str(ev_mouse)] == 1
        finally:
            hk.stop()

    assert len(triggers) == 1
    assert len(releases) == 1
    assert hk._rescan_thread is None
    assert not hk._watched


def test_evdev_replug_same_event_node_reattaches(tmp_path: Path):
    """Unplugging event0 and replugging a keyboard on event0 re-attaches cleanly."""
    ev0 = tmp_path / "event0"
    ev0.write_text("kbd0")
    dev0 = _FakeDevice(str(ev0), is_keyboard=True)
    registry = {str(ev0): dev0}
    open_counts: dict[str, int] = {}
    triggered_ev = threading.Event()

    fake_evdev = _make_fake_evdev(registry, open_counts)
    hk = EvdevHotkey(rescan_secs=0.03, input_dir=tmp_path)

    with patch.dict(sys.modules, {"evdev": fake_evdev}):
        hk.start("ctrl+alt+v", triggered_ev.set)
        try:
            dev0.disconnect()
            # Swap in a fresh device instance at the same /dev/input/event0 path
            dev0_new = _FakeDevice(str(ev0), is_keyboard=True)
            registry[str(ev0)] = dev0_new

            waiter = threading.Event()
            for _ in range(50):
                if open_counts.get(str(ev0), 0) >= 2:
                    break
                waiter.wait(0.02)
            assert open_counts[str(ev0)] == 2

            dev0_new.push(
                _FakeEvent(_ECODES.KEY_LEFTCTRL, 1),
                _FakeEvent(_ECODES.KEY_LEFTALT, 1),
                _FakeEvent(_ECODES.KEY_V, 1),
            )
            assert triggered_ev.wait(timeout=1.5)
        finally:
            hk.stop()


_can_read = EvdevHotkey.can_read    # conftest replaces it for each test


def test_a_start_without_a_keyboard_waits_for_one(tmp_path: Path):
    """A KVM switch points elsewhere, and only a power button is there."""
    button = tmp_path / "event0"
    button.write_text("power")
    registry = {str(button): _FakeDevice(str(button), is_keyboard=False, name="Power Button")}
    pressed = threading.Event()
    hk = EvdevHotkey(rescan_secs=0.02, input_dir=tmp_path)
    with patch.dict(sys.modules, {"evdev": _make_fake_evdev(registry, {})}):
        assert _can_read(hk)
        hk.start("ctrl+alt+v", pressed.set)
        try:
            node = tmp_path / "event3"
            registry[str(node)] = back = _FakeDevice(str(node), is_keyboard=True)
            node.write_text("kbd")
            back.push(*(_FakeEvent(k, 1) for k in (_ECODES.KEY_LEFTCTRL, _ECODES.KEY_LEFTALT,
                                                   _ECODES.KEY_V)))
            assert pressed.wait(2)
        finally:
            hk.stop()


def test_can_read_without_a_node(tmp_path: Path):
    with patch.dict(sys.modules, {"evdev": _make_fake_evdev({}, {})}):
        assert not _can_read(EvdevHotkey(input_dir=tmp_path))
