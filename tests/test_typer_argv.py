"""No typer puts the dictated text in a helper's argv.

argv is readable by every user in /proc/<pid>/cmdline and lands in a failed
call's CalledProcessError, which older versions logged. Text may go over
stdin, a socket or a library call; it may never be an argument. Every way to
start a process is captured, for every backend and route that spawns one.
"""
from __future__ import annotations

import os
import subprocess
import sys
from unittest.mock import MagicMock

import pytest

from voiceio import clipboard_read
from voiceio.platform import Platform
from voiceio.typers import modifier_guard
from voiceio.typers import ydotool as ydotool_mod

SENTINEL = "zq-sentinel-7731 dictated words"
# Typed as is by every keystroke tool; also an ASCII-only US-keymap string,
# so ydotool 1.x types it rather than pasting.
NON_ASCII = "café zq-sentinel-7731"

WAYLAND = Platform(os="linux", display_server="wayland", desktop="gnome",
                   has_ydotool=True, has_wl_copy=True, has_wtype=True,
                   has_input_group=True, has_uinput_access=True)
X11 = Platform(os="linux", display_server="x11", desktop="unknown",
               has_xdotool=True, has_xclip=True)
MAC = Platform(os="darwin", display_server="quartz", desktop="macos")


class _Spawns:
    """Every argv a process was started with, plus the stdin it got."""

    def __init__(self):
        self.argvs: list[list[str]] = []
        self.stdin: list[bytes] = []

    def record(self, args, kwargs):
        argv = [args] if isinstance(args, (str, bytes)) else list(args)
        self.argvs.append([a.decode() if isinstance(a, bytes) else str(a) for a in argv])
        data = kwargs.get("input")
        if data is not None:
            self.stdin.append(data if isinstance(data, bytes) else str(data).encode())

    def run(self, args, *a, **kw):
        self.record(args, kw)
        out = "" if kw.get("text") or kw.get("universal_newlines") else b""
        return subprocess.CompletedProcess(args, 0, stdout=out, stderr=out)

    def call(self, args, *a, **kw):
        self.record(args, kw)
        return 0

    def check_output(self, args, *a, **kw):
        self.record(args, kw)
        return "" if kw.get("text") else b""

    def popen(self, args, *a, **kw):
        self.record(args, kw)
        proc = MagicMock()
        proc.returncode = 0
        proc.poll.return_value = 0
        proc.wait.return_value = 0
        proc.communicate.side_effect = lambda input=None, timeout=None: (
            self.stdin.append(input) if input else None, (b"", b""))[1]
        return proc

    def spawn(self, *args, **kw):
        # os.exec*/spawn*/posix_spawn: argv is the list argument
        argv = next((a for a in args if isinstance(a, (list, tuple))), list(args))
        self.record(argv, {})
        return 0


@pytest.fixture
def spawns(monkeypatch):
    s = _Spawns()
    monkeypatch.setattr(subprocess, "run", s.run)
    monkeypatch.setattr(subprocess, "call", s.call)
    monkeypatch.setattr(subprocess, "check_call", s.call)
    monkeypatch.setattr(subprocess, "check_output", s.check_output)
    monkeypatch.setattr(subprocess, "Popen", s.popen)
    for name in ("execv", "execve", "execvp", "execvpe", "execl", "execlp",
                 "spawnv", "spawnve", "spawnvp", "spawnvpe", "posix_spawn",
                 "posix_spawnp", "system", "popen"):
        if hasattr(os, name):
            monkeypatch.setattr(os, name, s.spawn)
    # Every helper "installed" and usable, so each backend takes its real route.
    monkeypatch.setattr("shutil.which", lambda name, *a, **k: f"/usr/bin/{name}")
    monkeypatch.setattr(ydotool_mod, "ydotoold_running", lambda: True)
    monkeypatch.setattr(ydotool_mod, "_has_uinput_access", lambda: True)
    monkeypatch.setattr(modifier_guard, "wait_for_release", lambda: None)
    monkeypatch.setattr("time.sleep", lambda s: None)
    return s


def _session(monkeypatch, platform: Platform):
    wayland = platform.display_server == "wayland"
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland" if wayland else "x11")
    if wayland:
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        monkeypatch.setenv("XDG_CURRENT_DESKTOP", "sway")
    else:
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setattr(clipboard_read, "detect", lambda: platform)
    monkeypatch.setattr(sys, "platform", "darwin" if platform.os == "darwin" else "linux")


def _assert_clean(spawns: _Spawns, text: str, *, expect_spawn: bool = True):
    if expect_spawn:
        assert spawns.argvs, "the backend spawned nothing: the test did not reach its route"
    for argv in spawns.argvs:
        for arg in argv:
            assert "zq-sentinel-7731" not in arg, f"dictated text in argv: {argv[0]} ..."


def _ydotool(monkeypatch, major: int, platform=WAYLAND):
    ydotool_mod._get_ydotool_version.cache_clear()
    monkeypatch.setattr(ydotool_mod, "_get_ydotool_version", lambda: (major,))
    return ydotool_mod.YdotoolTyper(platform)


def _keystroke_cases():
    from voiceio.typers.clipboard import ClipboardTyper
    from voiceio.typers.wtype import WtypeTyper
    from voiceio.typers.xdotool import XdotoolTyper
    return {
        "xdotool": (X11, lambda mp: XdotoolTyper()),
        "wtype": (WAYLAND, lambda mp: WtypeTyper()),
        "ydotool-1.x": (WAYLAND, lambda mp: _ydotool(mp, 1)),
        "ydotool-0.x": (WAYLAND, lambda mp: _ydotool(mp, 0)),
        "clipboard-wayland": (WAYLAND, lambda mp: ClipboardTyper(WAYLAND)),
        "clipboard-wayland-restore": (WAYLAND, lambda mp: ClipboardTyper(
            WAYLAND, restore_clipboard=True)),
        "clipboard-x11": (X11, lambda mp: ClipboardTyper(X11)),
        "clipboard-macos": (MAC, lambda mp: ClipboardTyper(MAC)),
    }


@pytest.mark.parametrize("case", sorted(_keystroke_cases()))
@pytest.mark.parametrize("text", [SENTINEL, NON_ASCII, SENTINEL + "\nsecond line"],
                         ids=["ascii", "non-ascii", "multiline"])
def test_keystroke_typers_keep_text_out_of_argv(monkeypatch, spawns, case, text):
    platform, factory = _keystroke_cases()[case]
    _session(monkeypatch, platform)
    if platform.os == "darwin":
        from voiceio.typers import macos_keys
        monkeypatch.setattr(macos_keys, "paste", lambda: None)
        monkeypatch.setattr(macos_keys, "backspace", lambda n: None)
    typer = factory(monkeypatch)
    typer.type_text(text)
    typer.delete_chars(3)
    _assert_clean(spawns, text)
    # The text did reach a helper, over stdin (or the test proves nothing).
    assert any(b"zq-sentinel-7731" in data for data in spawns.stdin)


def test_ydotool_0x_pastes_with_ydotool_and_never_types(monkeypatch, spawns):
    _session(monkeypatch, WAYLAND)
    _ydotool(monkeypatch, 0).type_text(SENTINEL)
    _assert_clean(spawns, SENTINEL)
    assert not any(argv[:2] == ["ydotool", "type"] for argv in spawns.argvs)
    assert any(argv[0] == "wl-copy" for argv in spawns.argvs)
    assert any(argv[:2] == ["ydotool", "key"] for argv in spawns.argvs)


def test_ydotool_0x_probe_needs_a_copy_tool(monkeypatch, spawns):
    _session(monkeypatch, WAYLAND)
    monkeypatch.setattr("shutil.which",
                        lambda name, *a, **k: None if name == "wl-copy" else f"/usr/bin/{name}")
    probe = _ydotool(monkeypatch, 0).probe()
    assert not probe.ok and "0.x" in probe.reason


@pytest.mark.parametrize("platform", [WAYLAND, X11], ids=["wayland", "x11"])
@pytest.mark.parametrize("focused", [True, False], ids=["commit", "paste"])
def test_ibus_typer_keeps_text_out_of_argv(monkeypatch, spawns, platform, focused):
    from voiceio.typers.ibus import IBusTyper
    _session(monkeypatch, platform)
    typer = IBusTyper(platform)
    sent: list[str] = []
    monkeypatch.setattr(typer, "_send", lambda msg: sent.append(msg) or True)
    monkeypatch.setattr(typer, "_field", lambda secs: "focused" if focused else "unfocused")
    typer.update_preedit(SENTINEL)
    typer.commit_text(SENTINEL)
    _assert_clean(spawns, SENTINEL)
    assert any(b"zq-sentinel-7731" in data for data in spawns.stdin)   # clipboard copy
    assert any("zq-sentinel-7731" in msg for msg in sent)               # engine socket


@pytest.mark.parametrize("platform", [WAYLAND, X11, MAC], ids=["wayland", "x11", "macos"])
def test_clipboard_copy_keeps_text_out_of_argv(monkeypatch, spawns, platform):
    _session(monkeypatch, platform)
    assert clipboard_read.copy_text(SENTINEL)
    _assert_clean(spawns, SENTINEL)
    assert any(b"zq-sentinel-7731" in data for data in spawns.stdin)


def test_fcitx_bridge_spawns_nothing(monkeypatch, spawns):
    from voiceio.typers import fcitx_bridge
    typer = fcitx_bridge.FcitxBridgeTyper()
    monkeypatch.setattr(typer, "_send", lambda op, payload: None)
    typer.type_text(SENTINEL)
    typer.delete_chars(2)
    _assert_clean(spawns, SENTINEL, expect_spawn=False)


def test_every_spawning_typer_module_is_covered():
    """A new typer module that starts processes must get a case above."""
    import pathlib

    import voiceio.typers as pkg
    covered = {"xdotool", "wtype", "ydotool", "clipboard", "ibus", "paste", "keymap",
               "base"}
    spawning = {p.stem for p in pathlib.Path(pkg.__file__).parent.glob("*.py")
                if "import subprocess" in p.read_text()}
    assert spawning <= covered, spawning - covered
