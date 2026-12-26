"""Recording bubble: the line protocol and the daemon side of the helper process.

The helper itself (AppKit) is replaced by a pipe: these tests read the exact
bytes the daemon writes, the way _panel.py reads them. Only the last test runs
the real helper, on macOS.
"""
from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from voiceio import bubble, config
from voiceio.bubble import _panel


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
    assert config.BubbleConfig().enabled is True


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


def test_importing_never_loads_appkit():
    code = ("import sys, voiceio.app, voiceio.bubble._panel; "
            "assert 'AppKit' not in sys.modules and 'Quartz' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


# ── daemon side ─────────────────────────────────────────────────────────

def test_off_macos_nothing_starts(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(bubble, "_spawn", lambda: pytest.fail("spawned off macOS"))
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
