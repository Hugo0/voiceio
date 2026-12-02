"""macOS key injection through Quartz, with Quartz mocked: no real key events."""
from __future__ import annotations

import sys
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


def test_paste_is_command_v_with_only_the_command_flag(quartz):
    macos_keys.paste()
    assert quartz.posted == [(9, True, COMMAND), (9, False, COMMAND)]
    assert set(quartz.taps) == {quartz.kCGHIDEventTap}


def test_backspace_posts_n_presses_with_no_flags(quartz):
    macos_keys.backspace(3)
    assert quartz.posted == [(51, True, 0), (51, False, 0)] * 3


def test_clipboard_typer_pastes_and_deletes_without_osascript(monkeypatch, quartz):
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
    assert "background service" in probe.fix_hint
    assert "terminal is not enough" in probe.fix_hint
