"""Two dictations in quick succession, the first still decoding when the second
is stopped: both are typed, in the order they were spoken."""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest
from fakes import FakeDecoder
from test_robustness import _make_vio

from voiceio import app, feedback, history
from voiceio.state import DaemonState


def _slow() -> FakeDecoder:
    """The final decode of the first dictation waits for `go`."""
    dec = FakeDecoder()
    dec.go, dec.waiting = threading.Event(), threading.Event()
    texts = iter(["first words", "second words", "third words"])

    def transcribe(audio, *, final, context):
        text = next(texts)
        if text == "first words":
            dec.waiting.set()
            assert dec.go.wait(5)
        return text
    dec.transcribe.side_effect = transcribe
    return dec


@pytest.fixture(params=[True, False], ids=["streamed", "batch"])
def rig(request, monkeypatch):
    dec = _slow()
    vio, typer, _ = _make_vio(dec)
    vio._streaming = request.param
    typed, told = [], []
    typer.type_text = typed.append
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: told.append(title))
    # Drafts would take a text each: only the final passes decode here.
    monkeypatch.setattr("voiceio.streaming.StreamingSession._worker_loop", lambda self: None)
    yield vio, dec, typed, told
    dec.go.set()


def _dictate(vio):
    vio._last_hotkey = 0
    vio.on_hotkey()
    assert vio._state is DaemonState.RECORDING
    vio.recorder._callback(np.full((16000, 1), 0.3, np.float32), 16000, None, None)
    vio._request_stop()


def _settle(vio, secs=5.0):
    end = time.monotonic() + secs
    while vio._output_pending() and time.monotonic() < end:
        time.sleep(0.005)
    assert not vio._output_pending() and vio._state is DaemonState.IDLE


def _words(typed):
    return " ".join("".join(typed).lower().split())


def test_both_are_typed_in_order(rig):
    vio, dec, typed, told = rig
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    time.sleep(0.05)
    assert typed == []
    dec.go.set()
    _settle(vio)
    assert _words(typed) in ("first words second words", "first wordssecond words")
    assert [e["text"].lower() for e in history.read()] == ["second words", "first words"]
    assert not any(e.get("superseded") for e in history.read()) and told == []
    assert history.last_text().lower() == "second words"


def test_cancelling_the_second_still_types_the_first(rig):
    vio, dec, typed, _ = rig
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    released = []
    vio._typers.end = released.append
    vio.cancel()
    assert vio._state is DaemonState.IDLE
    time.sleep(0.03)
    assert released == []               # the first still needs the text field
    dec.go.set()
    _settle(vio)
    assert _words(typed) == "first words" and released == [1, 2]
    _dictate(vio)
    _settle(vio)
    assert _words(typed).endswith("second words")   # the decoder never saw the cancelled one


def test_cancelling_the_second_deletes_its_recording_at_once(rig):
    vio, dec, _, _ = rig
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    vio._spool.flush()
    first, second = (vio._spool.path(rid, 16000) for rid in (1, 2))
    assert first.exists() and second.exists()
    vio.cancel()
    vio._spool.flush()
    assert first.exists() and not second.exists()       # though the first still decodes
    dec.go.set()
    _settle(vio)


def test_a_cancelled_dictation_overtakes_nobody(rig, monkeypatch):
    vio, dec, typed, told = rig
    monkeypatch.setattr(app, "transcribe_timeout", lambda secs: 0.05)
    monkeypatch.setattr(app, "_OUTPUT_EXTRA_SECS", 0.0)
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    vio.cancel()
    time.sleep(0.15)                    # past the time the second would wait
    dec.go.set()
    _settle(vio)
    assert _words(typed) == "first words" and told == []


@pytest.mark.parametrize("cancel", [True, False])
def test_the_last_one_that_is_typed_is_copied(rig, cancel):
    vio, dec, typed, _ = rig
    copied = []
    vio._copy_result_async = lambda text: copied.append(text.strip().lower())
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    if cancel:
        vio.cancel()
    dec.go.set()
    _settle(vio)
    assert copied == (["first words"] if cancel else ["second words"])


def test_a_cancelled_recording_leaves_the_text_field_to_the_one_before(rig):
    vio, dec, typed, _ = rig
    released = []
    vio._typers.end = released.append
    _dictate(vio)
    assert dec.waiting.wait(5)
    vio._last_hotkey = 0
    vio.on_hotkey()
    vio.cancel()
    time.sleep(0.03)
    assert released == []
    dec.go.set()
    _settle(vio)
    end = time.monotonic() + 5
    while len(released) < 2 and time.monotonic() < end:
        time.sleep(0.005)
    assert _words(typed) == "first words" and sorted(released) == [1, 2]


def test_the_second_waits_for_a_text_that_is_being_typed(rig, monkeypatch):
    vio, dec, typed, told = rig
    monkeypatch.setattr(app, "transcribe_timeout", lambda secs: 0.05)
    monkeypatch.setattr(app, "_OUTPUT_EXTRA_SECS", 0.0)
    typing, on = threading.Event(), threading.Event()

    def type_text(text):
        if "irst" in text:
            typing.set()
            assert on.wait(5)
        typed.append(text)
    vio._typers.typer.type_text = type_text
    dec.go.set()
    _dictate(vio)
    assert typing.wait(5)
    _dictate(vio)
    time.sleep(0.15)                    # past the time the second would wait
    assert typed == []
    on.set()
    _settle(vio)
    assert _words(typed) in ("first words second words", "first wordssecond words")
    assert told == [] and not any(e.get("superseded") for e in history.read())


# Batch: the engine decodes one at a time, and a hung decode ends by its own timeout.
@pytest.mark.parametrize("rig", [True], indirect=True, ids=["streamed"])
def test_one_that_hangs_is_overtaken_and_told(rig, monkeypatch):
    vio, dec, typed, told = rig
    monkeypatch.setattr(app, "transcribe_timeout", lambda secs: 0.05)
    monkeypatch.setattr(app, "_OUTPUT_EXTRA_SECS", 0.0)
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    end = time.monotonic() + 5
    while not typed and time.monotonic() < end:
        time.sleep(0.005)
    assert _words(typed) == "second words"
    dec.go.set()
    _settle(vio)
    assert _words(typed) == "second words"
    assert told == ["VoiceIO: a dictation was not typed"]
    assert vio._undelivered.lower() == "first words"
