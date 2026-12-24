"""The user's keys and clicks on X11 against a real server (Xvfb): "the user"
is the server's own keyboard and mouse, "a program" its XTEST devices, which
is how xdotool types."""
from __future__ import annotations

import collections
import ctypes
import ctypes.util
import os
import shutil
import subprocess
import threading
import time
import types

import pytest

from voiceio.hotkeys import activity

pytest.importorskip("Xlib")
_LIBS = [ctypes.util.find_library(n) for n in ("X11", "Xi", "Xtst")]
if not shutil.which("Xvfb") or not all(_LIBS):
    pytest.skip("needs Xvfb, libXi and libXtst", allow_module_level=True)

A, V, D, LEFT, F9, ESC, CTRL, ALT, SUPER, SHIFT, MUTE, PIPE, ALTGR = (
    30, 47, 32, 105, 67, 1, 29, 56, 125, 42, 113, 43, 100)


class _DeviceInfo(ctypes.Structure):
    _fields_ = [("id", ctypes.c_ulong), ("type", ctypes.c_ulong), ("name", ctypes.c_char_p),
                ("num_classes", ctypes.c_int), ("use", ctypes.c_int), ("classinfo", ctypes.c_void_p)]


class _Server:
    """An Xvfb, with keys pressed on a chosen device."""

    def __init__(self):
        # A number of our own: Xvfb's choice is the lowest free one, and a
        # server on its way out removes the socket of the next one there.
        self.name = f":{1000 + os.getpid()}"
        self.proc = subprocess.Popen(
            ["Xvfb", self.name, "-screen", "0", "640x480x24", "-nolisten", "tcp"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.x11, self.xi, self.xtst = (ctypes.CDLL(lib) for lib in _LIBS)
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.dpy = None
        for _ in range(200):
            self.dpy = self.x11.XOpenDisplay(self.name.encode())
            if self.dpy:
                break
            time.sleep(0.05)
        assert self.dpy, "Xvfb takes no connection"
        self.dpy = ctypes.c_void_p(self.dpy)
        self.xi.XListInputDevices.restype = ctypes.POINTER(_DeviceInfo)
        self.xi.XOpenDevice.restype = ctypes.c_void_p
        n = ctypes.c_int()
        infos = self.xi.XListInputDevices(self.dpy, ctypes.byref(n))
        self.devices = {infos[i].name.decode(): infos[i].id for i in range(n.value)}

    def _open(self, name):
        return ctypes.c_void_p(self.xi.XOpenDevice(self.dpy, ctypes.c_ulong(self.devices[name])))

    def press(self, *codes, device="Xvfb keyboard"):
        dev = self._open(device)
        for down, order in ((1, codes), (0, codes[::-1])):
            for code in order:
                self.xtst.XTestFakeDeviceKeyEvent(
                    self.dpy, dev, code + 8, down, None, 0, ctypes.c_ulong(0))
        self.x11.XSync(self.dpy, 0)

    def click(self, button=1, device="Xvfb mouse"):
        dev = self._open(device)
        for down in (1, 0):
            self.xtst.XTestFakeDeviceButtonEvent(
                self.dpy, dev, button, down, None, 0, ctypes.c_ulong(0))
        self.x11.XSync(self.dpy, 0)

    def program_types(self, *codes):
        for down, order in ((1, codes), (0, codes[::-1])):
            for code in order:
                self.xtst.XTestFakeKeyEvent(self.dpy, code + 8, down, ctypes.c_ulong(0))
        self.x11.XSync(self.dpy, 0)


@pytest.fixture(scope="module")
def server():
    s = _Server()
    yield s
    s.proc.terminate()
    s.proc.wait(10)


@pytest.fixture
def watched(server, monkeypatch):
    from voiceio.hotkeys.x11_keys import X11Keys
    monkeypatch.setenv("DISPLAY", server.name)
    monkeypatch.setattr(activity, "_typed", float("-inf"))
    monkeypatch.setattr(activity, "_chord", float("-inf"))
    monkeypatch.setattr(activity, "_clicks", collections.deque(maxlen=8))
    monkeypatch.setattr(activity, "_seen", collections.deque(maxlen=32))
    keys = X11Keys(lambda: ["ctrl +alt+v", "escape", "super+f9", "hyper+x", "ctrl+|"])
    keys.start()
    assert keys.ready.wait(5)
    yield keys
    keys.stop()


def _settled(server, t0, want):
    """What activity makes of what was pressed. For "nothing", the mute key marks
    the end: once it was seen, so was everything before it."""
    deadline = time.monotonic() + 3
    while activity.typed_since(t0) is not want and time.monotonic() < deadline:
        time.sleep(0.01)
    if want is False:
        seen = len(activity._seen)
        server.press(MUTE)
        while len(activity._seen) == seen and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(activity._seen) > seen, "the watcher is deaf"
    return activity.typed_since(t0)


@pytest.mark.parametrize("codes, typed", [
    ((A,), True), ((SHIFT, A), True), ((LEFT,), True), ((CTRL, A), True),
    ((ALT, D), None), ((SUPER, D), None), ((F9,), None),
    ((SHIFT,), False), ((CTRL, ALT, V), False), ((ESC,), False), ((SUPER, F9), False),
    ((CTRL, SHIFT, PIPE), False),       # Ctrl+|
    ((CTRL, PIPE), None),               # Ctrl+\\
])
def test_the_users_keys(server, watched, codes, typed):
    t0 = time.monotonic()
    server.press(*codes)
    assert _settled(server, t0, typed) is typed


def test_what_a_program_types_does_not_count(server, watched):
    t0 = time.monotonic()
    server.program_types(A)
    server.program_types(CTRL, V)
    server.click(device="Virtual core XTEST pointer")
    assert _settled(server, t0, False) is False


def test_a_click_counts(server, watched):
    t0 = time.monotonic()
    server.click()
    assert _settled(server, t0, None) is None       # until it is known to be no command


@pytest.fixture
def unconnected(monkeypatch):
    """Events handed over directly, for devices Xvfb doesn't have. Never with
    a running watcher: its connection belongs to its thread."""
    from voiceio.hotkeys.x11_keys import X11Keys
    monkeypatch.setattr(activity, "_typed", float("-inf"))
    monkeypatch.setattr(activity, "_chord", float("-inf"))
    monkeypatch.setattr(activity, "_clicks", collections.deque(maxlen=8))
    keys = X11Keys(lambda: ["ctrl+alt+v"])
    keys._names = {10: "Laptop keyboard", 11: "USB keyboard", 12: "Mouse"}
    pointer = types.SimpleNamespace(root_x=300, root_y=300)
    keys._x = types.SimpleNamespace(
        keysym_to_keycode=lambda keysym: V + 8 if keysym == ord("v") else 0,
        # Right Alt is AltGr
        keycode_to_keysym=lambda keycode, column: ord("v") if keycode == V + 8 else 0xfe03,
        screen=lambda: types.SimpleNamespace(
            width_in_pixels=640, height_in_pixels=480,
            root=types.SimpleNamespace(query_pointer=lambda: pointer)))
    keys.pointer = pointer
    return keys


def test_the_wheel_does_not(unconnected):
    t0 = time.monotonic()
    unconnected._button(4, 12)
    assert activity.typed_since(t0) is False
    unconnected._button(3, 12)
    assert activity.typed_since(t0) is None


def test_modifiers_and_key_on_two_keyboards_are_one_hotkey(unconnected):
    t0 = time.monotonic()
    unconnected._key_down(CTRL + 8, 10)
    unconnected._key_down(ALT + 8, 10)
    unconnected._key_down(V + 8, 11)
    assert activity.typed_since(t0) is False
    unconnected._key_up(ALT + 8, 10)
    unconnected._key_up(CTRL + 8, 10)
    unconnected._key_up(V + 8, 11)
    unconnected._key_down(V + 8, 11)
    assert activity.typed_since(t0) is True


def test_altgr_is_not_alt(unconnected):
    unconnected._combos = lambda: ["alt+v"]
    t0 = time.monotonic()
    unconnected._key_down(ALT + 8, 10)
    unconnected._key_down(V + 8, 10)
    assert activity.typed_since(t0) is False        # the hotkey
    unconnected._key_up(V + 8, 10)
    unconnected._key_up(ALT + 8, 10)
    unconnected._key_down(ALTGR + 8, 10)
    unconnected._key_down(V + 8, 10)
    assert activity.typed_since(t0) is None         # a character of the layout


@pytest.mark.parametrize("x, y, depth", [(300, 300, 180), (300, 10, 10), (300, 470, 10),
                                         (5, 300, 5), (630, 300, 10)])
def test_how_far_from_the_edge_a_click_was(unconnected, x, y, depth):
    unconnected.pointer.root_x, unconnected.pointer.root_y = x, y
    unconnected._button(1, 12)
    assert [d for _, d in activity._clicks] == [depth]


def test_with_evdev_only_clicks_are_watched(server, watched, monkeypatch):
    from voiceio.hotkeys.x11_keys import X11Keys
    watched.stop()
    keys = X11Keys(list, keys=False)
    keys.start()
    assert keys.ready.wait(5)
    t0 = time.monotonic()
    server.press(A)
    server.click()
    try:
        assert _settled(server, t0, None) is None
    finally:
        keys.stop()


def test_one_watcher_for_all_hotkeys(monkeypatch):
    from voiceio.hotkeys import x11_keys
    calls = []

    class Fake:
        def __init__(self, combos, keys):
            self.combos = combos
            calls.append(keys)

        def start(self):
            calls.append("start")

        def stop(self):
            calls.append("stop")
    monkeypatch.undo()      # conftest: no watcher in tests
    monkeypatch.setattr(x11_keys, "X11Keys", Fake)
    monkeypatch.setattr(x11_keys, "_shared", None)
    x11_keys.follow("a", "ctrl+alt+v")
    x11_keys.follow("b", "escape")
    assert x11_keys._shared.combos() == ["ctrl+alt+v", "escape"]
    x11_keys.unfollow("a")
    x11_keys.unfollow("a")
    assert calls == [True, "start"]
    x11_keys.unfollow("b")
    assert calls == [True, "start", "stop"] and not x11_keys._users


def test_a_watcher_stops(server, watched):
    thread = watched._thread
    watched.stop()
    assert not thread.is_alive()
    watched.stop()


def test_no_server_is_no_trouble(monkeypatch):
    from voiceio.hotkeys.x11_keys import X11Keys
    monkeypatch.setenv("DISPLAY", ":987")
    keys = X11Keys(list)
    keys.start()
    keys._thread.join(5)
    assert not keys._thread.is_alive() and not keys.ready.is_set()
    keys.stop()


def test_a_server_that_does_not_answer_holds_nothing_up(monkeypatch):
    from Xlib import display

    from voiceio.hotkeys.x11_keys import X11Keys
    asked, let_go = threading.Event(), threading.Event()

    def never(*a):
        asked.set()
        let_go.wait(20)
        raise OSError("gone")
    monkeypatch.setattr(display, "Display", never)
    keys = X11Keys(list)
    t0 = time.monotonic()
    keys.start()
    assert time.monotonic() - t0 < 1
    assert asked.wait(5)
    let_go.set()
    keys.stop()
