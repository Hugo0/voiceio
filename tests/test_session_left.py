"""The screen is locked, or someone else sits at the computer: nothing is
recorded, typed or read aloud there, and no text is lost."""
from __future__ import annotations

import sys
import threading
import time
from unittest.mock import MagicMock

import pytest
from test_mic_gone import _wait
from test_two_dictations import _dictate, _settle, rig  # noqa: F401 — a fixture

from voiceio import app, history
from voiceio.presence import SessionProbe
from voiceio.state import DaemonState


@pytest.fixture
def seat(monkeypatch):
    """What logind says: a word, None (nothing), or something to call."""
    seat = MagicMock(why="")
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(SessionProbe, "shut_out",
                        lambda self: seat.why() if callable(seat.why) else seat.why)
    return seat


@pytest.mark.parametrize("why", ["locked", "inactive"])
def test_a_recording_ends_when_the_session_is_left(rig, seat, monkeypatch, why):  # noqa: F811
    vio, dec, _, _ = rig
    dec.go.set()
    monkeypatch.setattr(app, "_MIC_CHECK_SECS", 0.005)
    monkeypatch.setattr(app, "_SESSION_CHECK_SECS", 0.01)
    vio.on_hotkey()
    time.sleep(0.05)
    assert vio._state is DaemonState.RECORDING
    seat.why = why
    _wait(lambda: vio._state is not DaemonState.RECORDING)
    _settle(vio)


def test_a_text_finished_meanwhile_waits_for_the_user(rig, seat):  # noqa: F811
    vio, dec, typed, told = rig
    _dictate(vio)
    assert dec.waiting.wait(5)
    seat.why = "locked"
    dec.go.set()
    _settle(vio)
    vio._on_decoder_ok()
    assert typed == [] and told == []
    assert vio._undelivered.lower() == "first words" == history.last_text().lower()
    seat.why = ""
    vio._on_decoder_ok()
    vio._on_decoder_ok()
    assert told == ["VoiceIO: a dictation was not typed"]
    seat.why = "inactive"
    vio.paste_last()
    _settle(vio)
    assert typed == []
    seat.why = ""
    vio.paste_last()
    _settle(vio)
    assert "".join(typed).lower() == "first words"


def test_without_an_answer_the_last_one_holds(rig, seat, monkeypatch):  # noqa: F811
    vio, _, _, _ = rig
    monkeypatch.setattr(app, "_SESSION_WAIT_SECS", 0.02)
    hangs = threading.Event()
    seat.why = hangs.wait
    assert vio._away() == ""                # never known otherwise
    seat.why = "locked"
    _wait(lambda: vio._away() == "locked")
    for seat.why in (None, hangs.wait):
        assert vio._away() == "locked"
    hangs.set()


def test_the_clipboard_is_read_aloud_only_to_its_user(rig, seat, monkeypatch):  # noqa: F811
    vio, _, _, _ = rig
    vio._tts_player, vio._tts_engine = MagicMock(), MagicMock()
    vio._tts_player.is_playing.return_value = False
    read = []
    monkeypatch.setattr("voiceio.clipboard_read.read_text", lambda: read.append(1))
    seat.why = "inactive"
    vio.on_tts_hotkey()
    assert read == []
    seat.why = ""
    vio.on_tts_hotkey()
    assert read == [1]
