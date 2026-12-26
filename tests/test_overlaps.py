"""What goes wrong or happens at the wrong moment around a dictation's end
(reading 3 of 26 December 2026)."""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_finish_dictation import _Run
from test_two_dictations import _dictate, _settle, rig  # noqa: F401

from voiceio import app
from voiceio.state import DaemonState


@pytest.fixture(params=[True, False], ids=["streamed", "batch"])
def streaming(request):
    return request.param


def _begin(vio):
    vio._last_hotkey = 0
    vio.on_hotkey()
    assert vio._state is DaemonState.RECORDING
    vio.recorder._callback(np.full((16000, 1), 0.3, np.float32), 16000, None, None)


# ── the microphone goes off, whatever the chime does ─────────────────────

@pytest.mark.parametrize("how", ["stop", "cancel", "tail"])
def test_a_chime_without_a_thread_does_not_leave_the_microphone_on(rig, monkeypatch, how):  # noqa: F811
    vio, dec, typed, _ = rig
    dec.go.set()
    monkeypatch.setattr(vio._quiet, "stop", MagicMock(side_effect=RuntimeError("can't start new thread")))
    vio.cfg.audio.input_latency_ms = 20 if how == "tail" else 0
    _begin(vio)
    if how == "cancel":
        vio.cancel()
    else:
        vio._last_hotkey = 0
        vio.on_hotkey()
    end = time.monotonic() + 3
    while vio._state is DaemonState.RECORDING and time.monotonic() < end:
        time.sleep(0.01)
    assert not vio.recorder.is_recording
    _settle(vio)
    assert typed == ([] if how == "cancel" else ["First words"])


def test_a_tail_without_a_timer_stops_at_once(rig, monkeypatch):  # noqa: F811
    vio, dec, typed, _ = rig
    dec.go.set()
    vio.cfg.audio.input_latency_ms = 60_000
    _begin(vio)
    monkeypatch.setattr(app.threading.Timer, "start", MagicMock(side_effect=RuntimeError("no thread")))
    vio._last_hotkey = 0
    vio.on_hotkey()
    assert not vio.recorder.is_recording
    _settle(vio)
    assert typed == ["First words"]


# ── cancelled, or a password field, while something is asked ─────────────

@pytest.mark.parametrize("what", ["cancel", "password"])
def test_no_model_gets_what_was_called_off_while_the_app_was_looked_up(monkeypatch, streaming, what):
    answers = []

    def before(vio):
        def lookup(rid, wait=0.0):
            if wait:
                if what == "cancel":
                    vio.cancel()
                else:
                    vio._password_rids.add(rid)
            return False
        vio._may_be_raw = lookup
        final_pass = vio.engine.final_pass
        vio.engine.final_pass = lambda t, ask: answers.append(ask()) or final_pass(t, ask)
    r = _Run(monkeypatch, streaming, before=before)
    assert answers and not any(answers) and not r.kept


@pytest.mark.parametrize("what", ["cancel", "password"])
def test_nothing_is_typed_if_it_is_called_off_while_the_session_is_asked(monkeypatch, what):
    def before(vio):
        def away():
            vio.cancel() if what == "cancel" else vio._password_rids.add(7)
            return ""
        vio._away = away
        vio._notify_password = lambda: None
    r = _Run(monkeypatch, False, before=before)
    assert "typed" not in r.did and not r.kept and "discard a.wav" in r.did


# ── what a typer says about one text is not lost to the next dictation ───

def test_the_next_recording_does_not_hide_that_a_password_field_refused(monkeypatch):
    from voiceio.typers.ibus import IBusTyper

    class Keys(IBusTyper):
        def __init__(self):
            self._continue = False

        def _send(self, text):
            return True

        def type_text(self, text):
            self.refused = True
            self.prepare()          # another recording begins

        def into_password_field(self, wait=0.0):
            return False

    def before(vio):
        vio._typers.typer = typer = Keys()
        vio._typers.type_with_fallback = typer.type_text
        vio._notify_refused = lambda: None
    r = _Run(monkeypatch, False, before=before)
    assert r.vio._refused == "hello there" and not r.kept


# ── paste-last ───────────────────────────────────────────────────────────

def test_a_new_dictation_types_nothing_before_paste_last_has(rig, monkeypatch):  # noqa: F811
    vio, dec, typed, _ = rig
    dec.go.set()
    vio._untyped[0, 1] = "the last one"
    asked, answer = threading.Event(), threading.Event()
    away = vio._away

    def slow(*args):
        if not asked.is_set():
            asked.set()
            assert answer.wait(5)
        return away(*args)
    monkeypatch.setattr(vio, "_away", slow)
    vio.paste_last()
    assert asked.wait(5)
    waits_for = []
    after = app.StreamingSession.set_after
    monkeypatch.setattr(app.StreamingSession, "set_after",
                        lambda self, *events: waits_for.extend(events) or after(self, *events))
    _dictate(vio)
    if vio._streaming:
        assert vio._undoing[-1] in waits_for and not vio._undoing[-1].is_set()
    time.sleep(0.1)
    assert typed == []
    answer.set()
    _settle(vio)
    assert typed == ["the last one", "First words"]


def test_paste_last_keeps_to_its_own_input_source(monkeypatch):
    from test_paste_last import _make_app
    vio = _make_app("ibus")
    kept = []
    vio._output_thread = lambda target, *args: kept.append((target, args))
    vio._untyped[0, 1] = "again"
    vio.paste_last()
    vio._get_sm().recording_id += 1        # a recording begins before the thread runs
    (target, args), = kept
    vio._typers.typer.claimed_field.return_value = "password"
    target(*args)
    vio._typers.begin.assert_called_once_with(None)
    vio._typers.end.assert_called_once_with(None)
    assert all(e.is_set() for e in vio._undoing)


# ── no thread to finish on ───────────────────────────────────────────────

def test_a_dictation_that_gets_no_thread_is_finished_by_the_health_check(rig, monkeypatch):  # noqa: F811
    vio, dec, typed, _ = rig
    dec.go.set()
    _begin(vio)
    start = threading.Thread.start
    monkeypatch.setattr(threading.Thread, "start", MagicMock(side_effect=RuntimeError("can't start new thread")))
    vio._last_hotkey = 0
    vio.on_hotkey()
    monkeypatch.setattr(threading.Thread, "start", start)
    assert typed == [] and vio._output_pending()
    vio._run_unstarted()
    assert typed == ["First words"] and not vio._output_pending()
    assert vio._state is DaemonState.IDLE and vio._last_output.done.is_set()


def test_without_threads_paste_last_and_a_dictation_do_not_wait_for_each_other(rig, monkeypatch):  # noqa: F811
    """Both are finished by the health check, one after the other. And there is
    still no thread to ask whether the session is locked."""
    vio, dec, typed, _ = rig
    dec.go.set()
    go, done = threading.Event(), threading.Event()
    threading.Thread(target=lambda: go.wait(5) and (vio._run_unstarted(), done.set()), daemon=True).start()
    vio._untyped[0, 1] = "the last one"
    _begin(vio)
    monkeypatch.setattr(threading.Thread, "start", MagicMock(side_effect=RuntimeError("can't start new thread")))
    vio._last_hotkey = 0
    vio.on_hotkey()
    vio.paste_last()        # while a streamed one is finished, it does nothing
    go.set()
    assert done.wait(5)
    assert typed == (["First words"] if vio._streaming else ["First words", "the last one"])


def test_words_that_were_not_typed_keep_their_recording(monkeypatch):
    kept = []

    def before(vio):
        vio._away = MagicMock(side_effect=OSError)
        vio._keep_failed = lambda rid, part: kept.append(rid)
    r = _Run(monkeypatch, False, before=before)
    assert kept == [7] and "typed" not in r.did


def test_an_old_refusal_does_not_delete_a_new_recording(monkeypatch, streaming):
    kept = []

    def before(vio):
        vio._typers.typer.refused = True        # of the last text, by a password field
        vio._keep_failed = lambda rid, part: kept.append(rid)
        vio._discard_cancelled_audio = lambda extra: pytest.fail("deleted")
    _Run(monkeypatch, streaming, None, before=before)
    assert kept == [7]


@pytest.mark.parametrize("then", [True, False])
def test_what_is_kept_was_allowed_when_it_was_said(monkeypatch, streaming, then):
    """The settings are read again when the next recording begins."""
    from types import SimpleNamespace

    def before(vio):
        vio._consents = {7: (SimpleNamespace(retain_audio=then, capture_context=then, capture_intermediates=then),
                             SimpleNamespace(enabled=then))}
    r = _Run(monkeypatch, streaming, before=before)
    assert ("wav" in r.did) is then and r.titles == ["Mail" if then else None]
    assert ("trace" in r.did) is (then and streaming)
    assert r.kept[0]["persist"] is then and r.kept[0]["extra"]["context"] == ("Mail" if then else None)


def test_the_last_window_title_is_forgotten_when_it_is_not_captured(rig):  # noqa: F811
    vio, dec, _, _ = rig
    dec.go.set()
    vio.cfg.data.capture_context = vio.cfg.model.screen_vocabulary = False
    vio._context_title = "Bank"
    _begin(vio)
    assert vio._context_title is None and vio._consents
    vio.cancel()
    _settle(vio)
    assert not vio._consents


def test_the_health_check_does_that():
    from voiceio import watchdog
    ran, shutdown = [], threading.Event()
    kwargs = dict.fromkeys(("decoder", "recorder", "typers", "ibus", "session", "is_idle", "is_recording",
                            "on_decoder_failed", "on_hotkey"), MagicMock())
    dog = watchdog.Watchdog(MagicMock(), **kwargs, shutdown=shutdown,
                            run_unstarted=lambda: ran.append(1) or shutdown.set())
    dog.check = lambda: None
    watchdog_interval, watchdog._HEALTH_CHECK_INTERVAL = watchdog._HEALTH_CHECK_INTERVAL, 0.01
    try:
        dog._loop()
    finally:
        watchdog._HEALTH_CHECK_INTERVAL = watchdog_interval
    assert ran == [1]
