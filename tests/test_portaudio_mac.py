"""portaudio_mac.detach(): PortAudio's IsRunning listener off every stream.

The listener deadlocks a stream stop on macOS 26+ (PortAudio #1174). Tests
open no audio device (conftest), so these check which PortAudio build gets
the fix; the stop itself was measured in a separate process (the commit
message has the numbers).
"""
from __future__ import annotations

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
    pytest.importorskip("sounddevice")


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
