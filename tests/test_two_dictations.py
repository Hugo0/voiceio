"""Two dictations in quick succession, the first still decoding when the second
is stopped: both are typed, in the order they were spoken."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fakes import FakeDecoder
from test_robustness import _make_vio

from voiceio import app, feedback, history, outputs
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
    del typer.update_preedit    # no StreamingTyper: Python 3.11 asks a mock with hasattr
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
    disk = threading.Event()            # slow: the writer is behind
    vio._spool._queue.put(("flush", 0, SimpleNamespace(set=lambda: disk.wait(5))))
    vio.cancel()
    assert first.exists() and not second.exists()       # though the first still decodes
    disk.set()
    dec.go.set()
    _settle(vio)


def test_a_cancelled_dictation_overtakes_nobody(rig, monkeypatch):
    vio, dec, typed, told = rig
    monkeypatch.setattr(app, "transcribe_timeout", lambda secs: 0.05)
    monkeypatch.setattr(outputs, "EXTRA_SECS", 0.0)
    in_turn, cancelled = vio._outputs.in_turn, threading.Event()

    def once_cancelled(prior, *args):   # on a slow machine the wait was over before the cancel
        if prior is not None:
            assert cancelled.wait(5)
            time.sleep(max(0.0, prior.until - time.monotonic()))
        in_turn(prior, *args)
    monkeypatch.setattr(vio._outputs, "in_turn", once_cancelled)
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    released = []
    vio._typers.end = released.append
    vio.cancel()
    cancelled.set()
    time.sleep(0.15)                    # past the time the second would wait
    assert released == []               # the first still needs the text field
    dec.go.set()
    _settle(vio)
    assert _words(typed) == "first words" and told == [] and released == [1, 2]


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
    monkeypatch.setattr(outputs, "EXTRA_SECS", 0.0)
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
    monkeypatch.setattr(outputs, "EXTRA_SECS", 0.0)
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
    assert [t.lower() for t in vio._untyped.texts.values()] == ["first words"]


@pytest.mark.parametrize("rig", [False], indirect=True, ids=["batch"])
def test_no_model_gets_a_cancelled_dictation(rig, monkeypatch):
    vio, dec, _, _ = rig
    asks, final_pass = [], vio.engine.final_pass
    monkeypatch.setattr(vio.engine, "final_pass", lambda title, ask: asks.append(ask) or final_pass(title, ask))
    _dictate(vio)
    assert dec.waiting.wait(5)
    vio.cancel()
    assert [ask() for ask in asks] == [False]
    dec.go.set()
    _settle(vio)


def test_a_dictation_keeps_the_pipeline_it_began_with(rig):
    vio, dec, typed, _ = rig
    _dictate(vio)
    assert dec.waiting.wait(5)
    vio.engine.pipeline = MagicMock(raw=False)      # another polish level since
    dec.go.set()
    _settle(vio)
    assert _words(typed) == "first words"
    vio.engine.pipeline.assert_not_called()


def test_a_password_field_seen_late_still_counts(rig):
    vio, dec, typed, told = rig
    _dictate(vio)
    assert dec.waiting.wait(5)
    vio._check_field(1, MagicMock(into_password_field=lambda wait: True))
    assert not vio._may_use_model(1) and vio._may_use_model(2)
    dec.go.set()                        # the focus is elsewhere by now
    _settle(vio)
    assert typed == [] == history.read() and not vio._untyped.texts and not vio._takes
    assert told == ["VoiceIO: that is a password field"]


@pytest.mark.parametrize("rig", [True], indirect=True, ids=["streamed"])
def test_one_cancelled_while_it_decodes_overtakes_nobody(rig, monkeypatch):
    vio, dec, typed, told = rig
    monkeypatch.setattr(app, "transcribe_timeout", lambda secs: 0.05)
    monkeypatch.setattr(outputs, "EXTRA_SECS", 0.0)
    texts, second, on = dec.transcribe.side_effect, threading.Event(), threading.Event()

    def transcribe(audio, **kw):
        text = texts(audio, **kw)
        if text == "second words":
            second.set()
            assert on.wait(5)
        return text
    dec.transcribe.side_effect = transcribe
    _dictate(vio)
    assert dec.waiting.wait(5)
    _dictate(vio)
    assert second.wait(5)               # it no longer waits for the first
    vio.cancel()
    dec.go.set()
    on.set()
    _settle(vio)
    assert _words(typed) == "first words" and told == []


@pytest.mark.parametrize("rig", [True], indirect=True, ids=["streamed"])
@pytest.mark.parametrize("stopped", [False, True])
def test_a_cancel_waits_for_no_typer(rig, monkeypatch, stopped):
    vio, dec, typed, _ = rig
    monkeypatch.setattr(app, "_CANCEL_WAIT_SECS", 0.02, raising=False)
    vio._last_hotkey = 0
    vio.on_hotkey()
    session = vio._session
    if stopped:
        vio.recorder._callback(np.full((16000, 1), 0.3, np.float32), 16000, None, None)
        vio._request_stop()
        assert dec.waiting.wait(5)
    with session._apply_lock:           # a typer that hangs
        cancel = threading.Thread(target=vio.cancel, daemon=True)
        cancel.start()
        cancel.join(2)
        assert not cancel.is_alive() and not vio._hotkey_lock.locked()
        assert vio._state is DaemonState.IDLE
        if not stopped:                 # what it typed is deleted before new words come
            vio._last_hotkey = 0
            vio.on_hotkey()
            vio._session._process_and_display("a b c", np.zeros(9), final=False)
            assert typed == []
            vio.cancel()
    dec.go.set()
    _settle(vio)
    assert typed == []


@pytest.mark.parametrize("rig", [True], indirect=True, ids=["streamed"])
@pytest.mark.parametrize("then", ["dictate", "paste-last"])
def test_nothing_is_typed_until_a_cancelled_one_is_taken_back(rig, monkeypatch, then):
    vio, dec, typed, _ = rig
    dec.go.set()
    monkeypatch.setattr(app, "_CANCEL_WAIT_SECS", 0.02)
    disk, forget = threading.Event(), vio._spool.cancel
    monkeypatch.setattr(vio._spool, "cancel", lambda rid: (disk.wait(5), forget(rid)))
    vio.on_hotkey()
    session = vio._session
    take_back = session.cancel
    session.cancel = lambda: typed.append("taken back") or take_back()
    cancel = threading.Thread(target=vio.cancel, daemon=True)
    cancel.start()
    end = time.monotonic() + 5
    while vio._state is not DaemonState.IDLE and time.monotonic() < end:
        time.sleep(0.005)
    vio._hotkey_lock.acquire()          # its part under the lock is over
    vio._hotkey_lock.release()
    assert session._cancelled and session._stop_event.is_set()
    if then == "dictate":
        _dictate(vio)
    else:
        vio._untyped.texts[0, 1] = "first words"
        vio.paste_last()
    time.sleep(0.05)
    assert typed == []
    disk.set()
    _settle(vio)
    assert typed[0] == "taken back" and _words(typed[1:]) == "first words"


def test_a_cancel_that_fails_blocks_nothing(rig, monkeypatch):
    vio, _, _, _ = rig
    monkeypatch.setattr(vio._spool, "cancel", MagicMock(side_effect=RuntimeError("no")))
    vio.on_hotkey()
    vio.cancel()
    assert vio._outputs.undoing and all(e.is_set() for e in vio._outputs.undoing)


def test_paste_last_types_what_was_the_last_when_asked(rig):
    vio, _, typed, _ = rig
    history.append("old words")
    with vio._typing:                   # another one is typed at the moment
        vio.paste_last()
        history.append("new words")
    _settle(vio)
    assert typed == ["old words"]
