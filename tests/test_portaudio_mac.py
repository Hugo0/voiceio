"""portaudio_mac.detach(): PortAudio's IsRunning listener off every stream.

The listener deadlocks a stream stop on macOS 26+ (PortAudio #1174). Tests
open no audio device (conftest), so these check which PortAudio build gets
the fix; the stop itself was measured in a separate process (the commit
message has the numbers).
"""
from __future__ import annotations

import ctypes.util
import logging
import platform
import sys

import pytest

from voiceio import portaudio_mac


@pytest.fixture(autouse=True)
def fresh_lookup():
    portaudio_mac._listener.cache_clear()
    yield
    portaudio_mac._listener.cache_clear()


def _apple_silicon():
    if sys.platform != "darwin" or platform.machine() != "arm64":
        pytest.skip("CoreAudio on Apple silicon only")
    try:
        portaudio_mac.load_sounddevice()
    except ImportError:
        pytest.skip("no sounddevice")


@pytest.mark.parametrize("system, machine, bundled, own", [
    ("darwin", "arm64", True, True), ("darwin", "arm64", False, False),
    ("darwin", "x86_64", True, False), ("linux", "aarch64", True, False)])
def test_homebrews_portaudio_is_passed_over(monkeypatch, tmp_path, system, machine, bundled, own):
    """detach() knows the bundled build only. With Homebrew's in its place a
    stream stop could hang again."""
    (tmp_path / "sounddevice.py").write_text(
        "from ctypes.util import find_library\n"
        "portaudio, other = find_library('portaudio'), find_library('c')\n")
    folder = tmp_path / "_sounddevice_data" / "portaudio-binaries"
    folder.mkdir(parents=True)
    (folder.parent / "__init__.py").touch()     # so that the real one is not found
    if bundled:
        (folder / "libportaudio.dylib").touch()
    monkeypatch.syspath_prepend(str(tmp_path))
    for name in ("sounddevice", "_sounddevice_data"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "platform", system)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    find = lambda name: f"/opt/homebrew/lib/lib{name}.dylib"     # noqa: E731
    monkeypatch.setattr(ctypes.util, "find_library", find)
    try:
        sd = portaudio_mac.load_sounddevice()
    finally:
        sys.modules.pop("sounddevice", None)    # monkeypatch puts the real one back
    assert (sd.portaudio is None) is own
    assert sd.other == find("c") and ctypes.util.find_library is find


def test_off_macos_it_does_nothing(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert portaudio_mac.detach(object()) is False


def test_the_bundled_portaudio_is_the_build_it_was_checked_against():
    """Fails when sounddevice bundles another PortAudio: check whether that one
    includes PortAudio #1175 (then delete portaudio_mac.py), or re-derive the
    listener offset, its code hash and the AudioUnit offsets for it."""
    _apple_silicon()
    assert portaudio_mac._listener() is not None


def test_another_portaudio_build_is_left_alone(monkeypatch, caplog):
    _apple_silicon()
    monkeypatch.setattr(portaudio_mac, "_LISTENER_SHA256", "0" * 64)
    with caplog.at_level(logging.INFO):
        assert portaudio_mac.detach(object()) is False
    assert "PortAudio build not recognised" in caplog.text


def test_a_test_double_is_not_a_portaudio_stream():
    _apple_silicon()
    assert portaudio_mac.detach(object()) is False
