"""macOS key injection through Quartz, with Quartz mocked: no real key events."""
from __future__ import annotations

import contextlib
import sys
import threading
import types
from unittest.mock import MagicMock, patch

import pytest

from voiceio.hotkeys import pynput_backend
from voiceio.typers import clipboard as clip_mod, macos_keys
from voiceio.typers.clipboard import ClipboardTyper

COMMAND = 0x100000


class FakeQuartz(types.ModuleType):
    """Records (keycode, down, flags) per posted event."""

    kCGEventSourceStateHIDSystemState = 1
    kCGEventFlagMaskCommand = COMMAND
    kCGHIDEventTap = 0

    def __init__(self):
        super().__init__("Quartz")
        self.posted: list[tuple[int, bool, int]] = []
        self.taps: list[int] = []

    def CGEventSourceCreate(self, state):
        return ("source", state)

    def CGEventCreateKeyboardEvent(self, source, keycode, down):
        return {"key": keycode, "down": down, "flags": 0}

    def CGEventSetFlags(self, event, flags):
        event["flags"] = flags

    def CGEventPost(self, tap, event):
        self.taps.append(tap)
        self.posted.append((event["key"], event["down"], event["flags"]))


@pytest.fixture
def quartz(monkeypatch):
    fake = FakeQuartz()
    monkeypatch.setitem(sys.modules, "Quartz", fake)
    return fake


# What `v` is on, per (UCKeyTranslate modifier state, key code), as read from
# the installed macOS layouts: 0 is no modifier, 1 is Command.
QWERTY = {(0, 9): "v", (1, 9): "v"}
DVORAK = {(0, 47): "v", (1, 47): "v", (0, 9): ".", (1, 9): "."}
DVORAK_QWERTY_COMMAND = {(0, 47): "v", (1, 9): "v", (1, 47): "."}
RUSSIAN = {(0, 9): "м", (1, 9): "v"}


class FakeLayout(types.ModuleType):
    """pynput's TIS layout reader over a fixed key table."""

    def __init__(self, keys):
        super().__init__("pynput._util.darwin")
        self.keys = keys
        self.reads: list[bool] = []   # was TIS_LOCK held, per layout read

    @contextlib.contextmanager
    def keycode_context(self):
        self.reads.append(pynput_backend.TIS_LOCK.locked())
        yield "layout"

    def keycode_to_string(self, context, keycode, modifier_state=0):
        return self.keys.get((modifier_state, keycode), "")


@pytest.fixture
def layout(monkeypatch):
    def use(keys):
        fake = FakeLayout(keys)
        monkeypatch.setitem(sys.modules, "pynput._util.darwin", fake)
        return fake
    use(QWERTY)
    return use


def test_paste_is_command_v_with_only_the_command_flag(quartz, layout):
    macos_keys.paste()
    assert quartz.posted == [(9, True, COMMAND), (9, False, COMMAND)]
    assert set(quartz.taps) == {quartz.kCGHIDEventTap}


@pytest.mark.parametrize(("keys", "keycode"), [
    (DVORAK, 47),                  # Cmd+V is where QWERTY has the period
    (DVORAK_QWERTY_COMMAND, 9),    # v moves only while Command is up
    (RUSSIAN, 9),                  # no plain v, but Command types Latin
    ({}, 9),                       # no layout data: the QWERTY V
])
def test_paste_uses_the_key_that_types_v_with_command(quartz, layout, keys, keycode):
    layout(keys)
    macos_keys.paste()
    assert quartz.posted == [(keycode, True, COMMAND), (keycode, False, COMMAND)]


def test_paste_reads_the_layout_only_while_no_listener_is_starting(quartz, layout):
    fake = layout(DVORAK)
    pynput_backend.TIS_LOCK.acquire()     # a listener still reading the layout
    paster = threading.Thread(target=macos_keys.paste)
    try:
        paster.start()
        paster.join(0.2)
        assert fake.reads == [] and quartz.posted == []
    finally:
        pynput_backend.TIS_LOCK.release()
    paster.join(2)
    assert fake.reads == [True]
    assert quartz.posted == [(47, True, COMMAND), (47, False, COMMAND)]


def test_paste_falls_back_to_qwerty_v_while_the_layout_stays_busy(
        monkeypatch, quartz, layout):
    monkeypatch.setattr(macos_keys, "_LAYOUT_WAIT_SECS", 0.05)
    fake = layout(DVORAK)
    with pynput_backend.TIS_LOCK:
        macos_keys.paste()
    assert fake.reads == []
    assert quartz.posted == [(9, True, COMMAND), (9, False, COMMAND)]


def test_backspace_posts_n_presses_with_no_flags(quartz, layout):
    fake = layout(DVORAK)
    macos_keys.backspace(3)
    assert quartz.posted == [(51, True, 0), (51, False, 0)] * 3
    assert fake.reads == []               # the same key on every layout


def test_clipboard_typer_pastes_and_deletes_without_osascript(monkeypatch, quartz, layout):
    monkeypatch.setattr(clip_mod.sys, "platform", "darwin")
    monkeypatch.setattr(clip_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    typer = ClipboardTyper()
    with patch.object(clip_mod.subprocess, "run") as run:
        typer.type_text("hello")
        typer.delete_chars(2)
    assert [c.args[0] for c in run.call_args_list] == [["pbcopy"]]
    assert run.call_args.kwargs["input"] == b"hello"
    assert quartz.posted == [(9, True, COMMAND), (9, False, COMMAND),
                             (51, True, 0), (51, False, 0), (51, True, 0), (51, False, 0)]


def test_accessibility_check_uses_ax_is_process_trusted(monkeypatch):
    for trusted in (True, False):
        services = types.ModuleType("ApplicationServices")
        services.AXIsProcessTrusted = MagicMock(return_value=trusted)
        monkeypatch.setitem(sys.modules, "ApplicationServices", services)
        assert pynput_backend._check_macos_accessibility() is trusted


def test_accessibility_check_assumes_ok_when_it_cannot_run(monkeypatch):
    monkeypatch.setitem(sys.modules, "ApplicationServices", None)   # import raises
    assert pynput_backend._check_macos_accessibility() is True


def test_missing_accessibility_hint_says_the_service_needs_it_too(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)
    monkeypatch.setitem(sys.modules, "pynput", types.ModuleType("pynput"))
    monkeypatch.setattr(pynput_backend, "_check_macos_accessibility", lambda: False)
    probe = pynput_backend.PynputHotkey().probe()
    assert not probe.ok
    assert "voiceio.app for the background service" in probe.fix_hint
    assert "voiceio doctor" in probe.fix_hint
