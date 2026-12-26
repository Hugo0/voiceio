"""The screen is locked, or someone else sits at the computer: nothing is
recorded, typed or read aloud there, and no text is lost."""
from __future__ import annotations

import sys
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_mic_gone import _wait
from test_two_dictations import _dictate, _settle, _words, rig  # noqa: F401 — a fixture

from voiceio import app, history, mic_watch
from voiceio.presence import MacSessionProbe, SessionProbe, SessionWatch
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
    monkeypatch.setattr(mic_watch, "CHECK_SECS", 0.005)
    monkeypatch.setattr(mic_watch, "SESSION_CHECK_SECS", 0.01)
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
    assert [t.lower() for t in vio._untyped.texts.values()] == ["first words"]
    assert history.last_text().lower() == "first words"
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
    monkeypatch.setattr(SessionWatch, "ANSWER_SECS", 0.02)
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


def test_all_texts_finished_meanwhile_wait_for_the_user(rig, seat):  # noqa: F811
    vio, dec, typed, told = rig
    vio.cfg.history.enabled = False
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    seat.why = "locked"
    dec.go.set()
    _settle(vio)
    seat.why = ""
    vio._on_decoder_ok()
    vio.paste_last()
    _settle(vio)
    assert "".join(typed).lower() == "first words\n\nsecond words" and len(told) == 1


def _slowly(why):
    return lambda: time.sleep(0.05) or why


def test_a_text_waits_for_a_slow_answer(rig, seat, monkeypatch):  # noqa: F811
    vio, dec, typed, _ = rig
    monkeypatch.setattr(app, "_SESSION_WAIT_SECS", 0.01)
    _dictate(vio)
    assert dec.waiting.wait(5)
    seat.why = _slowly("locked")
    dec.go.set()
    _settle(vio)
    assert typed == [] and len(vio._untyped.texts) == 1


def test_a_press_does_not_wait_for_it_but_the_recording_ends_at_once(rig, seat, monkeypatch):  # noqa: F811
    vio, dec, _, _ = rig        # the mic itself is not watched here: conftest
    monkeypatch.setattr(app, "_SESSION_WAIT_SECS", 0.01)
    dec.go.set()
    seat.why = _slowly("locked")
    vio.on_hotkey()
    assert vio._state is DaemonState.RECORDING
    _wait(lambda: vio._state is not DaemonState.RECORDING)
    _settle(vio)


def test_paste_last_looks_again_after_waiting_its_turn(rig, seat):  # noqa: F811
    vio, _, typed, _ = rig
    vio._untyped.texts[0, 1] = "some words"
    with vio._typing:
        vio.paste_last()
        time.sleep(0.05)
        seat.why = "locked"
    _settle(vio)
    assert typed == [] and vio._untyped.texts


def test_nothing_is_read_aloud_to_the_next_user(rig, seat):  # noqa: F811
    vio, _, _, _ = rig
    vio._tts_player, vio._tts_engine = MagicMock(), MagicMock()
    vio._tts_player.is_playing.return_value = False

    def synthesize(*a, **k):
        seat.why = "inactive"
        return [0.0], 16000
    vio._tts_engine.synthesize = synthesize
    vio._speak("some words", threading.Event())
    seat.why = ""
    vio._speak_now("some words")
    vio._tts_player.play.assert_not_called()


def test_a_mac_is_asked_too(rig, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(MacSessionProbe, "shut_out", lambda self: "locked")
    assert rig[0]._away() == "locked"


def test_a_newer_answer_counts_when_the_text_is_typed(rig, seat, monkeypatch):  # noqa: F811
    vio, dec, typed, _ = rig

    def asked(wait=None):       # and a press asked again meanwhile
        vio._seat._said = ("inactive", time.monotonic())
        return ""
    _dictate(vio)
    assert dec.waiting.wait(5)
    monkeypatch.setattr(vio, "_away", asked)
    dec.go.set()
    _settle(vio)
    assert typed == [] and len(vio._untyped.texts) == 1


def test_paste_last_looks_again_after_asking_the_field(rig, seat):  # noqa: F811
    vio, _, _, _ = rig

    def field():
        seat.why = "locked"         # nobody else asks meanwhile
        return "focused"
    vio._typers.typer = typer = MagicMock(claimed_field=field, refused=False, unfinished=False)
    typer.name = "ibus"
    vio._paste_now("some words", {})
    typer.type_text.assert_not_called()


def test_the_notice_says_that_the_start_is_there(rig, seat, monkeypatch):  # noqa: F811
    vio, dec, typed, _ = rig
    told = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(body))
    vio.on_hotkey()
    if vio._streaming:
        vio._session._process_and_display("first second third", np.zeros(9, np.float32), final=False)
        assert _words(typed) == "first second"
    vio.recorder._callback(np.full((16000, 1), 0.3, np.float32), 16000, None, None)
    vio._request_stop()
    assert dec.waiting.wait(5)
    seat.why = "locked"
    dec.go.set()
    _settle(vio)
    seat.why = ""
    vio._on_decoder_ok()
    assert len(told) == 1 and ("Part of it may be there already." in told[0]) is vio._streaming
