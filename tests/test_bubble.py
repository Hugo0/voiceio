"""Recording bubble: the line protocol and the daemon side of the helper process.

The helper itself (AppKit, GTK) is replaced by a pipe: these tests read the
exact bytes the daemon writes, the way _panel.py reads them. Only the last two
tests run a real helper, on macOS and on a Wayland desktop with layer-shell.
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from voiceio import bubble, config, platform
from voiceio.bubble import _panel, _panel_gtk


class FakeHelper:
    """Stands in for the helper's Popen: stdin is a real non-blocking pipe."""

    def __init__(self) -> None:
        self._read_fd, write_fd = os.pipe()
        os.set_blocking(write_fd, False)
        self.stdin = os.fdopen(write_fd, "wb")
        self.returncode: int | None = None
        self.pid = 4242
        self.killed = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("helper", timeout)
        return self.returncode

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    def lines(self) -> list[str]:
        """Every complete line written so far (and nothing else may be there)."""
        os.set_blocking(self._read_fd, False)
        data = b""
        try:
            while chunk := os.read(self._read_fd, 65536):
                data += chunk
        except BlockingIOError:
            pass
        assert data == b"" or data.endswith(b"\n"), "a line was written in pieces"
        return data.decode().splitlines()


@pytest.fixture(autouse=True)
def _fresh_bubble():
    """The bubble keeps module state: start every test from a stopped one."""
    bubble.stop()
    yield
    bubble.stop()


def _start_with_fakes(monkeypatch, show_text: bool):
    """bubble.start() on "macOS" with fake helpers; the list grows per spawn."""
    spawned: list[FakeHelper] = []

    def spawn():
        spawned.append(FakeHelper())
        return spawned[-1]

    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(bubble.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(bubble, "_spawn", spawn)
    bubble.start(show_text=show_text)
    return spawned


@pytest.fixture
def helpers(monkeypatch):
    """A bubble that shows the words heard (show_text on)."""
    spawned = _start_with_fakes(monkeypatch, show_text=True)
    yield spawned
    for h in spawned:
        h.returncode = 0
    bubble.stop()


@pytest.fixture
def status_helpers(monkeypatch):
    """The default bubble: a status only, no words."""
    spawned = _start_with_fakes(monkeypatch, show_text=False)
    yield spawned
    for h in spawned:
        h.returncode = 0
    bubble.stop()


# ── protocol ────────────────────────────────────────────────────────────

def test_parse_splits_command_from_argument():
    assert _panel.parse("recording\n") == ("recording", "")
    assert _panel.parse("text\n") == ("text", "")
    assert _panel.parse("text hello  there\n") == ("text", "hello  there")


def test_tail_is_one_line():
    assert bubble.tail("hello\nworld \t again ") == "hello world again"


def test_tail_keeps_the_end_and_fits_an_atomic_write():
    words = " ".join(f"word{i}" for i in range(200))
    line = bubble.tail(words)
    assert words.endswith(line) and len(line.encode()) <= bubble._MAX_TEXT_BYTES
    assert len(f"text {line}\n".encode()) <= 512   # PIPE_BUF on macOS


def test_tail_never_splits_a_character():
    line = bubble.tail("ü" * 300)
    assert line == "ü" * (bubble._MAX_TEXT_BYTES // 2)


def test_what_the_daemon_writes_is_what_the_helper_reads(helpers):
    bubble.show("recording")
    bubble.set_text("so the first\nthing is")
    commands = [_panel.parse(line) for line in helpers[0].lines()]
    assert commands == [("text", ""), ("recording", ""), ("text", "so the first thing is")]


def test_status_only_sends_the_helper_no_text(status_helpers):
    bubble.show("recording")
    bubble.set_text("my secret words")
    bubble.set_text("my secret words and more")
    bubble.show("processing")
    bubble.show("idle")
    assert status_helpers[0].lines() == ["recording", "processing", "idle"]


def test_status_only_restart_shows_the_state_without_text(status_helpers):
    bubble.show("recording")
    bubble.set_text("halfway through")
    status_helpers[0].returncode = -11
    bubble.restart()
    assert status_helpers[1].lines() == ["recording"]


def test_the_bubble_defaults_to_status_only():
    assert config.BubbleConfig().show_text is False


def test_the_bubble_is_on_by_default_only_on_macos():
    assert config.BubbleConfig().enabled is (sys.platform == "darwin")


def test_show_text_is_read_from_the_config_file(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[bubble]\nshow_text = true\n")
    assert config.load(path).bubble.show_text is True


def test_example_config_documents_show_text():
    example = (Path(__file__).parent.parent / "config.example.toml").read_text()
    assert "show_text = false" in example


def test_listening_is_the_label_while_recording_without_words():
    assert _panel.PLACEHOLDER["recording"].startswith("Listening")
    assert _panel.PLACEHOLDER["processing"] == "Transcribing…"


def test_importing_never_loads_a_toolkit():
    code = ("import sys, voiceio.app, voiceio.bubble._panel, voiceio.bubble._panel_gtk; "
            "assert not {'AppKit', 'Quartz', 'gi'} & set(sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


# ── daemon side ─────────────────────────────────────────────────────────

def test_on_windows_nothing_starts(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(bubble, "_spawn", lambda: pytest.fail("spawned on Windows"))
    bubble.start()
    bubble.show("recording")
    assert bubble.is_alive()


def test_linux_runs_the_gtk_helper_with_the_system_python(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "find_system_python",
                        lambda probe: "/usr/bin/python3" if probe == _panel_gtk.PROBE else None)
    spawned = []
    monkeypatch.setattr(bubble, "_spawn",
                        lambda: spawned.append(list(bubble._command)) or FakeHelper())
    bubble.start()
    bubble._proc.returncode = 1
    bubble.restart()                  # the same helper again
    bubble._proc.returncode = 0
    assert spawned == [["/usr/bin/python3", _panel_gtk.__file__]] * 2


def test_linux_without_layer_shell_starts_nothing(monkeypatch):
    """GNOME, X11, or no gtk4-layer-shell: the probe finds no python."""
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(platform, "find_system_python", lambda probe: None)
    monkeypatch.setattr(bubble, "_spawn", lambda: pytest.fail("spawned without layer-shell"))
    bubble.start()
    bubble.show("recording")
    bubble.set_text("hello")
    assert bubble.is_alive()


def test_without_appkit_nothing_starts(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(bubble.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(bubble, "_spawn", lambda: pytest.fail("spawned without AppKit"))
    bubble.start()
    bubble.show("recording")


def test_states_and_text_are_sent_once(helpers):
    bubble.show("recording")
    bubble.show("recording")
    bubble.set_text("hello")
    bubble.set_text("hello")
    bubble.show("processing")
    bubble.show("idle")
    assert helpers[0].lines() == ["text", "recording", "text hello", "processing", "idle"]


def test_a_new_recording_starts_without_the_last_words(helpers):
    bubble.show("recording")
    bubble.set_text("first dictation")
    bubble.show("processing")
    bubble.show("recording")          # started while the first one finalizes
    bubble.set_text("first dictation")  # the same words again are news now
    assert helpers[0].lines()[-3:] == ["text", "recording", "text first dictation"]


def test_a_helper_that_stops_reading_never_blocks(helpers):
    t0 = time.monotonic()
    for i in range(5000):             # ~1 MB: far more than any pipe buffer
        bubble.set_text(f"{i} " + "x" * 150)
    assert time.monotonic() - t0 < 5
    lines = helpers[0].lines()        # whole lines only (asserted in lines())
    assert lines and all(line.startswith("text ") for line in lines)


def test_text_is_never_logged(helpers, caplog):
    caplog.set_level(logging.DEBUG)
    bubble.show("recording")
    for _ in range(5000):             # through the dropped-update path too
        bubble.set_text("my secret words " + "x" * 150)
    helpers[0].returncode = 1
    bubble.restart()
    assert "secret" not in caplog.text


def test_restart_shows_what_the_dead_helper_showed(helpers):
    bubble.show("recording")
    bubble.set_text("halfway through")
    assert bubble.is_alive()
    helpers[0].returncode = -11
    assert not bubble.is_alive()
    bubble.restart()
    assert len(helpers) == 2 and bubble.is_alive()
    assert helpers[1].lines() == ["text halfway through", "recording"]


def test_restart_gives_up_on_a_helper_that_keeps_dying(helpers, caplog):
    for _ in range(bubble._MAX_RESTARTS):
        helpers[-1].returncode = 1
        bubble.restart()
    assert len(helpers) == 1 + bubble._MAX_RESTARTS
    helpers[-1].returncode = 1
    bubble.restart()
    assert len(helpers) == 1 + bubble._MAX_RESTARTS
    assert bubble.is_alive()          # nothing left to bring back
    assert "recording bubble off" in caplog.text


def test_stop_asks_the_helper_to_quit(helpers):
    helper = helpers[0]
    helper.returncode = 0
    bubble.stop()
    assert helper.stdin.closed and not helper.killed
    bubble.show("recording")          # after stop: nowhere to send, no error


def test_stop_kills_a_helper_that_does_not_quit(helpers):
    helper = helpers[0]
    bubble.stop()
    assert helper.killed


# ── the real helper (macOS) ─────────────────────────────────────────────

@pytest.mark.skipif(sys.platform != "darwin", reason="the helper is an AppKit process")
def test_ctrl_c_in_the_terminal_does_not_keep_the_helper_alive():
    """Ctrl-C in the daemon's terminal reaches the helper too (one process
    group). Its KeyboardInterrupt went off in AppKit's quit callback, which
    swallows it: the helper never quit, and the daemon's shutdown sat in
    stop() until it killed the helper 3s later."""
    pytest.importorskip("AppKit")
    bubble.start()
    proc = bubble._proc
    time.sleep(1.5)                   # well past the helper's interpreter start
    os.kill(proc.pid, signal.SIGINT)
    time.sleep(0.2)
    # What stop() asks, without its 3s limit: a busy Mac may need longer, the
    # helper that swallowed the Ctrl-C never quit at all.
    try:
        bubble._write(proc, "quit")
        proc.stdin.close()
        assert proc.wait(timeout=30) == 0
    finally:
        bubble.stop()


@pytest.mark.parametrize("optimize", [0, 2])
@pytest.mark.parametrize("display, layer_shell, cairo, ok", [
    (True, True, True, True),
    (False, True, True, False),
    (True, False, True, False),
    (True, True, False, False),
])
def test_the_probe_says_no_also_under_pythonoptimize(
        monkeypatch, optimize, display, layer_shell, cairo, ok):
    gi = MagicMock()
    if not cairo:
        gi.require_foreign.side_effect = ImportError
    gi.repository.Gtk.init_check.return_value = display
    gi.repository.Gtk4LayerShell.is_supported.return_value = layer_shell
    for name, module in (("ctypes", MagicMock()), ("cairo", MagicMock()),
                         ("gi", gi), ("gi.repository", gi.repository)):
        monkeypatch.setitem(sys.modules, name, module)
    probe = compile(_panel_gtk.PROBE, "probe", "exec", optimize=optimize)
    if ok:
        exec(probe, {})
    else:
        with pytest.raises((SystemExit, ImportError)):
            exec(probe, {})


def test_the_gtk_helper_exits_rather_than_take_clicks(monkeypatch):
    class Exited(Exception):
        pass

    def leave(code):
        raise Exited(code)
    monkeypatch.setitem(sys.modules, "cairo", MagicMock())
    monkeypatch.setattr(_panel_gtk.os, "_exit", leave)
    window = MagicMock()
    _panel_gtk.Bubble._let_clicks_through(window)     # worked: stays
    window.get_surface().set_input_region.side_effect = TypeError
    with pytest.raises(Exited, match="1"):
        _panel_gtk.Bubble._let_clicks_through(window)


# ── voiceio doctor ──────────────────────────────────────────────────────

@pytest.mark.parametrize("desktop, display, enabled, python, says", [
    ("kde", "wayland", True, None, "Install:"),
    ("sway", "wayland", True, "/usr/bin/python3", ""),
    ("kde", "wayland", False, None, ""),          # the default on Linux: no advice
    ("gnome", "wayland", True, None, "this desktop can't show it"),
    ("i3", "x11", True, None, "this desktop can't show it"),
])
def test_doctor_says_why_a_bubble_that_is_on_does_not_show(
        monkeypatch, desktop, display, enabled, python, says):
    from voiceio import health
    cfg = config.Config()
    cfg.bubble.enabled = enabled
    monkeypatch.setattr(config, "load", lambda *a: cfg)
    monkeypatch.setattr(platform, "find_system_python", lambda probe: python)
    monkeypatch.setattr(platform, "_detect_pkg_manager", lambda: "dnf")
    why = health._bubble_problem(platform.Platform("linux", display, desktop))
    assert says in why if says else why == ""
    if says == "Install:":
        assert "gtk4-layer-shell" in why and "python3-cairo" in why and "gir1.2" not in why
        monkeypatch.setattr(platform, "_detect_pkg_manager", lambda: "apt")
        why = health._bubble_problem(platform.Platform("linux", display, desktop))
        # Debian's typelib package brings neither of the other two.
        assert "libgtk4-layer-shell0 gir1.2-gtk4layershell-1.0 gir1.2-gtk-4.0" in why


# ── the real helper (Linux) ─────────────────────────────────────────────

def test_the_gtk_helper_goes_through_its_states_and_quits(monkeypatch):
    """Runs only on a desktop that can show it: the probe decides."""
    if sys.platform != "linux" or not platform.find_system_python(_panel_gtk.PROBE):
        pytest.skip("needs Wayland with layer-shell, GTK4 and gtk4-layer-shell")
    bubble.start(show_text=True)
    proc = bubble._proc
    errors = []
    monkeypatch.setattr(bubble.log, "debug", lambda msg, *a: errors.append(msg % a))
    bubble.show("recording")
    bubble.set_text("my secret words")
    bubble.show("processing")
    bubble.show("idle")
    time.sleep(1.5)                   # past the interpreter's start
    os.kill(proc.pid, signal.SIGINT)  # Ctrl-C in the daemon's terminal: not for it
    time.sleep(0.2)
    try:
        bubble._write(proc, "quit")
        assert proc.wait(timeout=30) == 0
        assert not any(" on '" in e or "secret" in e for e in errors)
    finally:
        bubble.stop()
