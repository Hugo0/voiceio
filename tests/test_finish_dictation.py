"""How a dictation ends, streamed and in batch mode: what is typed, copied,
kept and told, in which order, and what is left behind."""
from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_robustness import _make_vio

from voiceio.core.engine import Transcript
from voiceio.spool import Spool
from voiceio.state import DaemonState

SR = 16000
SEGMENTS = ({"start": 0.0, "end": 1.0},)


class _Run:
    """One dictation from its stop to its end, every outside effect in `did`."""

    def __init__(self, monkeypatch, streaming, text="hello there", *, fails=False, abort=False,
                 decode_failed=False, during=None, before=None, clipboard="live", voiced=True):
        self.did: list = []
        vio, _, _ = _make_vio()
        self.vio, sm = vio, vio._get_sm()
        vio._streaming = streaming
        vio.cfg.output.copy_to_clipboard = clipboard
        vio.cfg.data.capture_context = True
        monkeypatch.setattr("voiceio.retention.save_audio", lambda *a: self.did.append("wav") or "a.wav")
        monkeypatch.setattr("voiceio.retention.discard_audio", lambda n: self.did.append(f"discard {n}"))
        monkeypatch.setattr("voiceio.retention.save_trace", lambda cfg, e: self.did.append("trace"))
        monkeypatch.setattr("voiceio.clipboard_read.copy_text",
                            lambda t: self.did.append(f"copy {t}") or True)
        vio._typers.typer = SimpleNamespace(name="xdotool")
        vio._copy_result_async = lambda t: self.did.append(f"copy {t}")
        vio._play_feedback = lambda t: self.did.append("chime")
        vio._notify_delivery_failed = lambda: self.did.append("notify")
        vio._warn_if_nothing_captured = lambda t, g: self.did.append("mic check")
        vio._end_recording = lambda rid: self.did.append(f"end {rid}")
        vio.engine.commit = self.commit
        self.kept: list[dict] = []
        self.titles: list = []
        final_pass = vio.engine.final_pass
        vio.engine.final_pass = lambda t, ask: self.titles.append(t) or final_pass(t, ask)

        vio._state = DaemonState.RECORDING
        sm.recording_id = 7
        vio._context_titles_map()[7] = "Mail"
        gen, rid, _ = sm.stop_recording(streaming=streaming)
        self.gen = gen
        if not streaming:
            sm.begin_batch(gen)
        audio = np.ones(2 * SR, np.float32)
        speech = SimpleNamespace(press=SR + 5, voiced_end=lambda start, end: SR + 9 if voiced else 0)

        def result():
            if during:
                during(vio)
            if text is None:
                raise RuntimeError("decoder died")
        if streaming:
            def stop(audio, speech):
                make = session.set_final_context.call_args.args[0]
                make()
                result()
                self.did.append("typed" if not fails else "not typed")
                return "" if abort else text
            session = MagicMock(interim_text="hel", raw_final_text="raw", final_segments=list(SEGMENTS),
                                final_latency={"decode": 1.0, "decode_failed": decode_failed}, delivery_failed=fails, trace=[], stop=stop)
            session.cancel.return_value = True
            vio._finalizing = session
        else:
            def transcribe(audio, bias=None):
                self.decoded = len(audio)
                result()
                return Transcript(text, "raw", SEGMENTS, {"decode": 1.0}, abort=abort)

            def type_it(t):
                if fails:
                    self.did.append("not typed")
                    raise OSError("helper died")
                self.did.append("typed")
            vio.engine.transcribe = transcribe
            vio._typers.type_with_fallback = type_it
        if before:
            before(vio)
        if streaming:
            vio._finish(audio, gen, rid, 2.5, speech, session)
        else:
            vio._finish(audio, gen, rid, 2.0, speech)
        # Nothing may be left behind, whatever happened.
        assert vio._finalizing is None and not sm.cancelled and not sm.batch_generations
        assert not vio._context_titles_map()
        assert sm.state in (DaemonState.IDLE, DaemonState.RECORDING)
        assert self.did.count("end 7") == 1

    def commit(self, text, **kw):
        self.did.append("keep")
        self.kept.append({"text": text, **kw})


def _newer(vio):
    sm = vio._get_sm()
    sm.generation += 1                  # stopped, waited for this one, gave up
    sm.overtake(sm.generation)          # and one more begun
    vio._state = DaemonState.RECORDING


def _cancel(vio):
    vio.cancel()


@pytest.fixture(params=[True, False], ids=["streamed", "batch"])
def streaming(request):
    return request.param


def test_typed_copied_and_kept(monkeypatch, streaming):
    r = _Run(monkeypatch, streaming)
    assert r.did == (["copy hel", "wav", "typed", "copy hello there", "chime", "keep", "trace",
                      "mic check", "end 7"] if streaming else
                     ["wav", "typed", "copy hello there", "chime", "keep", "end 7"])
    (kept,) = r.kept
    assert (kept["text"], kept["raw"], tuple(kept["segments"])) == ("hello there", "raw", SEGMENTS)
    assert kept["duration"] == (2.5 if streaming else 2.0)
    extra = kept["extra"]
    assert extra["audio"] == "a.wav" and extra["context"] == "Mail"
    assert extra["stop_press_sample"] == SR + 5 and extra["latency"]["decode"] == 1.0
    assert ("finalize_total" in extra["latency"]) is streaming
    assert not {"superseded", "delivery_failed"} & set(extra)
    assert r.titles == ["Mail"]
    assert r.vio._undelivered == ""


def test_text_that_could_not_be_typed_is_kept_and_told(monkeypatch, streaming):
    r = _Run(monkeypatch, streaming, fails=True)
    assert r.vio._undelivered == "hello there"
    assert r.kept[0]["extra"]["delivery_failed"] is True
    assert "notify" in r.did and "keep" in r.did
    assert "copy hello there" in r.did
    assert ("chime" in r.did) is streaming   # batch mode does not chime


def test_a_cancelled_dictation_keeps_nothing(monkeypatch, streaming):
    r = _Run(monkeypatch, streaming, during=_cancel)
    assert not r.kept and "discard a.wav" in r.did
    assert not {"copy hello there", "chime", "notify", "trace"} & set(r.did)
    r = _Run(monkeypatch, streaming, before=_cancel)
    assert not r.kept and r.did.count("wav") == r.did.count("discard a.wav")
    assert "chime" not in r.did


def test_an_overtaken_dictation_is_kept_and_told(monkeypatch, streaming):
    told = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(body))
    r = _Run(monkeypatch, streaming, during=_newer)
    assert r.vio._undelivered == "hello there"          # what paste-last types
    assert len(told) == 1 and "paste-last" in told[0]
    (kept,) = r.kept
    assert kept["extra"]["superseded"] is True and "latency" not in kept["extra"]
    assert tuple(kept.get("segments", ())) == (() if streaming else SEGMENTS)
    assert not {"copy hello there", "chime", "notify", "trace", "mic check"} & set(r.did)
    assert not _Run(monkeypatch, streaming, "", during=_newer).kept


@pytest.mark.parametrize("kw", [{"text": ""}, {"text": "scratch that", "abort": True}])
def test_no_text_keeps_nothing_and_checks_the_microphone(monkeypatch, streaming, kw):
    r = _Run(monkeypatch, streaming, **kw)
    assert not r.kept and not {"chime", "notify", "trace"} & set(r.did)
    assert ("mic check" in r.did) is streaming


def _spooled(monkeypatch, tmp_path, streaming, *args, **kw):
    """A _Run whose recording 7 is in the crash spool; what the user was told."""
    told = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(title + body))

    def spool_it(vio):
        vio._spool = Spool(tmp_path)
        vio._spool.begin(7, SR, prebuffer=np.ones(2 * SR, np.float32))
    return _Run(monkeypatch, streaming, *args, before=spool_it, **kw), told


def test_a_failing_decode_ends_the_dictation_keeps_the_recording_and_says_so(monkeypatch, tmp_path, streaming):
    r, told = _spooled(monkeypatch, tmp_path, streaming, None)
    assert not r.kept and r.did[-1] == "end 7" and "discard a.wav" not in r.did
    assert "chime" not in r.did
    r.vio._spool.finish(7)              # the end of the dictation deletes it no more
    r.vio._spool.flush()
    (path,) = tmp_path.glob("*.f32")
    assert r.vio._kept == {path: False}
    assert len(told) == 1 and "tries again" in told[0]

    def cancel_then_fail(vio):
        vio.cancel()
    r, told = _spooled(monkeypatch, tmp_path / "2", streaming, None, during=cancel_then_fail)
    assert not r.kept and "discard a.wav" in r.did and not r.vio._kept and not told


def test_a_failed_decode_whose_recording_is_gone_says_that(monkeypatch):
    told = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(body))
    r = _Run(monkeypatch, False, None)      # no runtime folder: nothing was spooled
    assert not r.vio._kept and told == ["The recording could not be kept. Please say it again."]


def test_a_draft_typed_for_a_failed_decode_is_kept_as_partial(monkeypatch, tmp_path):
    r, told = _spooled(monkeypatch, tmp_path, True, "hello", decode_failed=True)
    assert r.kept[0]["extra"]["partial"] is True
    assert "chime" not in r.did and len(told) == 1 and len(r.vio._kept) == 1
    assert "partial" not in _Run(monkeypatch, True).kept[0]["extra"]


@pytest.mark.parametrize("again", ["the words", None, ""])
def test_a_kept_recording_is_decoded_once_more_when_the_decoder_is_back(
        monkeypatch, tmp_path, again):
    r, told = _spooled(monkeypatch, tmp_path, False, None)
    vio, history = r.vio, []
    monkeypatch.setattr("voiceio.history.append", lambda t, **k: history.append((t, k["extra"])))
    result = Transcript(again, "raw") if again is not None else RuntimeError("still broken")
    vio.engine.transcribe = MagicMock(side_effect=[result])
    (path,) = vio._kept
    vio._watchdog._typers = MagicMock()
    vio.decoder.healthy.return_value = False
    vio.decoder.recover.side_effect = [RuntimeError("no worker"), None]
    vio._watchdog.check()
    assert vio._kept and vio._state is DaemonState.ERROR    # not while the decoder is down
    vio._watchdog.check()
    assert vio._state is DaemonState.IDLE
    vio.decoder.healthy.return_value = True
    for t in threading.enumerate():
        if t.name == "spool-retry":
            t.join(5)
    vio._watchdog.check()                           # once: nothing is left to retry
    assert vio.engine.transcribe.call_count == 1 and len(told) == 2
    assert path.exists() is (again is None)
    assert history == ([("the words", {"recovered": True})] if again else [])
    if again:
        assert "paste-last" in told[1] and "words" in told[1] and "the words" not in told[1]
        assert vio._undelivered == "the words"


def _retry(vio):
    vio._on_decoder_ok()
    for t in threading.enumerate():
        if t.name == "spool-retry":
            t.join(5)


def test_no_model_gets_a_recovered_recording(monkeypatch, tmp_path):
    r, _ = _spooled(monkeypatch, tmp_path, False, None)
    asked = []
    r.vio.engine.final_pass = lambda title, may: asked.append(may()) or MagicMock()
    r.vio.engine.transcribe = lambda *a, **k: Transcript("the words", "raw")
    _retry(r.vio)
    monkeypatch.setattr("voiceio.spool.orphans",
                        lambda: [(tmp_path / "gone.f32", np.ones(SR, np.float32), SR)])
    r.vio._recover_orphans()
    assert asked == [False, False]


def test_several_recovered_texts_can_all_be_pasted(monkeypatch, tmp_path):
    r, told = _spooled(monkeypatch, tmp_path, False, None)
    monkeypatch.setattr("voiceio.history.append", lambda *a, **k: False)
    texts = iter(["one two", "three"])
    r.vio.engine.transcribe = lambda *a, **k: Transcript(next(texts), "raw")
    files = [tmp_path / f"{i}.f32" for i in range(2)]
    monkeypatch.setattr("voiceio.spool.orphans",
                        lambda: [(p, np.ones(SR, np.float32), SR) for p in files])
    told.clear()
    r.vio._recover_orphans()
    assert r.vio._undelivered == "one two\n\nthree"
    assert len(told) == 1 and "2 dictations" in told[0] and "3 words" in told[0]


def test_after_a_typed_draft_the_recovery_says_so(monkeypatch, tmp_path):
    r, told = _spooled(monkeypatch, tmp_path, True, "hello", decode_failed=True)
    r.vio.engine.transcribe = lambda *a, **k: Transcript("hello there", "raw")
    _retry(r.vio)
    assert "The first part was typed already." in told[-1] and "types all of it" in told[-1]
    r, told = _spooled(monkeypatch, tmp_path, True, None)
    r.vio.engine.transcribe = lambda *a, **k: Transcript("hello there", "raw")
    _retry(r.vio)
    assert "recovered" in told[-1] and "typed already" not in told[-1]


@pytest.mark.parametrize("at", ["focus", "refused"])
def test_a_failed_decode_for_a_password_field_keeps_nothing(monkeypatch, tmp_path, streaming, at):
    told = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda title, body, **k: told.append(title))

    def password(vio):
        vio._spool = Spool(tmp_path)
        vio._spool.begin(7, SR, prebuffer=np.ones(2 * SR, np.float32))
        vio._typers.typer = SimpleNamespace(name="ibus", refused=at == "refused",
                                            into_password_field=lambda: at == "focus")
    r = _Run(monkeypatch, streaming, None, before=password)
    r.vio._spool.finish(7)
    r.vio._spool.flush()
    assert not r.vio._kept and not list(tmp_path.glob("*.f32")) and "discard a.wav" in r.did
    assert told == ["VoiceIO: that is a password field"]


def test_the_kept_recordings_are_bounded_while_running(monkeypatch, tmp_path):
    monkeypatch.setattr("voiceio.spool.MAX_ORPHANS", 1)
    r, told = _spooled(monkeypatch, tmp_path, False, None)
    vio = r.vio
    (first,) = vio._kept
    os.utime(first, (1000, 1000))
    assert len(told) == 1
    vio._spool.begin(8, SR, prebuffer=np.ones(SR, np.float32))
    vio._keep_failed(8, False)
    assert [p.name for p in vio._kept] == [vio._spool.path(8, SR).name]
    assert not first.exists() and "will be deleted" in told[-1]


def test_batch_decodes_only_up_to_the_end_of_speech(monkeypatch):
    r = _Run(monkeypatch, False)
    assert r.decoded == SR + 9
    r = _Run(monkeypatch, False, voiced=False)
    assert not hasattr(r, "decoded") and not r.kept


def test_the_early_copy_is_only_for_the_live_clipboard(monkeypatch):
    assert "copy hel" not in _Run(monkeypatch, True, clipboard="final").did


def test_a_refused_text_is_kept_in_memory_only(monkeypatch, streaming):
    notes = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda *a, **k: notes.append(a))
    r = _Run(monkeypatch, streaming, clipboard="final",
             before=lambda vio: setattr(vio._typers.typer, "refused", True))
    assert r.vio._undelivered == "hello there" and not r.kept
    assert "discard a.wav" in r.did and not {"copy hello there", "notify", "trace"} & set(r.did)
    ((title, body),) = notes
    assert "password" in title and "until your next dictation" in body and "paste-last" in body
    assert "hello" not in title + body


def test_a_text_typed_in_part_is_kept_and_told(monkeypatch, streaming):
    notes = []
    monkeypatch.setattr("voiceio.feedback.notify", lambda *a, **k: notes.append(a))
    def lost_focus(vio):
        vio._typers.typer.refused, vio._typers.typer.unfinished = False, True
    r = _Run(monkeypatch, streaming, before=lost_focus)
    assert r.vio._undelivered == "hello there" and len(r.kept) == 1
    assert [body for _, body in notes] == ["Only part of your text was typed; `voiceio paste-last` types all of it."]
