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

import pytest

from voiceio.hotkeys import activity

pytest.importorskip("Xlib")
_LIBS = [ctypes.util.find_library(n) for n in ("X11", "Xi", "Xtst")]
if not shutil.which("Xvfb") or not all(_LIBS):
    pytest.skip("needs Xvfb, libXi and libXtst", allow_module_level=True)

A, V, D, LEFT, F9, ESC, CTRL, ALT, SUPER, SHIFT, MUTE = 30, 47, 32, 105, 67, 1, 29, 56, 125, 42, 113


class _DeviceInfo(ctypes.Structure):
    _fields_ = [("id", ctypes.c_ulong), ("type", ctypes.c_ulong), ("name", ctypes.c_char_p),
                ("num_classes", ctypes.c_int), ("use", ctypes.c_int), ("classinfo", ctypes.c_void_p)]


class _Server:
    """An Xvfb, with keys pressed on a chosen device."""

    def __init__(self, tmp_path):
        r, w = os.pipe()
        self.proc = subprocess.Popen(
            ["Xvfb", "-displayfd", str(w), "-screen", "0", "640x480x24", "-nolisten", "tcp"],
            pass_fds=(w,), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.close(w)
        self.name = ":" + os.read(r, 16).decode().strip()
        os.close(r)
        self.x11, self.xi, self.xtst = (ctypes.CDLL(lib) for lib in _LIBS)
        self.x11.XOpenDisplay.restype = ctypes.c_void_p
        self.dpy = None
        for _ in range(100):    # now and then it names itself before it listens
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
def server(tmp_path_factory):
    s = _Server(tmp_path_factory)
    yield s
    s.proc.terminate()
    s.proc.wait(10)


@pytest.fixture
def watched(server, monkeypatch):
    from voiceio.hotkeys.x11_keys import X11Keys
    monkeypatch.setenv("DISPLAY", server.name)
    monkeypatch.setattr(activity, "_typed", float("-inf"))
    monkeypatch.setattr(activity, "_chord", float("-inf"))
    monkeypatch.setattr(activity, "_seen", collections.deque(maxlen=32))
    keys = X11Keys(lambda: ["ctrl +alt+v", "escape", "super+f9", "hyper+x"])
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


def test_the_wheel_does_not(server, watched):
    # Called directly: Xvfb's mouse has no wheel.
    t0 = time.monotonic()
    watched._button(4, server.devices["Xvfb mouse"])
    assert activity.typed_since(t0) is False
    watched._button(3, server.devices["Xvfb mouse"])
    assert activity.typed_since(t0) is None


def test_modifiers_and_key_on_two_keyboards_are_one_hotkey(server, watched):
    keyboard = server.devices["Xvfb keyboard"]
    t0 = time.monotonic()
    for code in (CTRL, ALT):
        watched._key_down(code + 8, keyboard)
    watched._key_down(V + 8, server.devices["Xvfb mouse"])      # stands in for a second one
    assert activity.typed_since(t0) is False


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
