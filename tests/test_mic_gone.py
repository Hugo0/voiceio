"""A mic that goes away in the middle of a dictation: noticed at once, opened
again without a long wait, and what is missing is said at the end."""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from test_robustness import _make_vio

from voiceio import app, feedback, mic_watch
from voiceio.config import AudioConfig
from voiceio.recorder import AudioRecorder
from voiceio.state import DaemonState

SR = 16000


def _wait(cond, secs=3.0):
    end = time.monotonic() + secs
    while not cond() and time.monotonic() < end:
        time.sleep(0.005)
    assert cond()


class _Mic:
    """The recorder's stream, seen from its health and its reopen."""

    def __init__(self, vio, fails: int):
        self.up, self.tries, self.fails = True, 0, fails
        vio.recorder.stream_health = lambda quiet=None: (self.up, "" if self.up else "stream not active")
        vio.recorder.reopen_stream = self.reopen

    def reopen(self, seen=None):
        self.tries += 1
        if self.tries <= self.fails:
            raise OSError("no such device")
        self.up = True


@pytest.fixture
def told(monkeypatch):
    told = []
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: told.append(title))
    monkeypatch.setattr(feedback, "_play", lambda name: told.append(name) if name == "alert" else None)
    monkeypatch.setattr(mic_watch, "CHECK_SECS", 0.005)
    monkeypatch.setattr(mic_watch, "RETRY_SECS", 0.01)
    monkeypatch.setattr(mic_watch, "STEADY_SECS", 0.02)
    return told


def test_it_is_opened_again_until_it_answers_and_told_once(told):
    vio, _, _ = _make_vio()
    mic = _Mic(vio, fails=4)
    vio.on_hotkey()
    mic.up = False
    _wait(lambda: mic.up)
    assert mic.tries == 5
    _wait(lambda: len(told) == 3)
    assert told == ["alert", "VoiceIO: microphone stopped sending audio",
                    "VoiceIO: the microphone is back"]
    assert vio._state is DaemonState.RECORDING
    mic.up = False                      # again, seconds later: not said again
    _wait(lambda: mic.tries == 6)
    time.sleep(0.05)
    assert len(told) == 3
    vio.cancel()


def test_a_mic_that_comes_back_for_a_moment_only_is_still_gone(told, monkeypatch):
    monkeypatch.setattr(mic_watch, "GONE_SECS", 0.2)
    monkeypatch.setattr(mic_watch, "STEADY_SECS", 0.1)
    vio, _, _ = _make_vio()
    mic = _Mic(vio, fails=0)
    vio.on_hotkey()
    looks = iter(range(10**6))      # up at two looks of three, for good
    vio.recorder.stream_health = lambda quiet=None: (next(looks) % 3 > 0, "no audio")
    _wait(lambda: vio._state is not DaemonState.RECORDING)
    assert mic.tries > 1 and "VoiceIO: the microphone is back" not in told
    _wait(lambda: not vio._output_pending())


def test_a_stop_that_is_withdrawn_leaves_the_mic_watched(told, monkeypatch):
    monkeypatch.setattr(mic_watch, "GONE_SECS", 0.02)
    vio, _, _ = _make_vio()
    mic = _Mic(vio, fails=10**6)
    vio.on_hotkey()
    vio._pending_stop = app._PendingStop(vio._recording, 60, lambda pending: None)
    mic.up = False
    time.sleep(0.1)
    assert vio._state is DaemonState.RECORDING      # that stop is on its way
    vio._resume()
    _wait(lambda: vio._state is not DaemonState.RECORDING)
    _wait(lambda: not vio._output_pending())


def test_a_mic_that_stays_away_ends_the_recording(told, monkeypatch):
    monkeypatch.setattr(mic_watch, "GONE_SECS", 0.05)
    vio, _, _ = _make_vio()
    mic = _Mic(vio, fails=10**6)
    vio.on_hotkey()
    mic.up = False
    _wait(lambda: vio._state is not DaemonState.RECORDING)
    _wait(lambda: not vio._output_pending())
    tries = mic.tries
    time.sleep(0.05)
    assert mic.tries == tries


def test_the_watchdog_leaves_the_mic_alone_while_recording():
    vio, _, _ = _make_vio()
    vio._watchdog._typers = MagicMock()
    mic = _Mic(vio, fails=0)
    mic.up = False
    vio._state = DaemonState.RECORDING
    vio._watchdog.check()
    assert mic.tries == 0
    vio._state = DaemonState.IDLE
    vio._watchdog.check()
    assert mic.tries == 1


def _recording(took: float, heard: float) -> AudioRecorder:
    rec = AudioRecorder(AudioConfig(auto_stop_silence_secs=0))
    rec._stream = MagicMock(closed=False, active=True, stopped=False)
    rec._callback(np.full((SR // 2, 1), 0.2, np.float32), SR // 2, None, None)   # pre-buffer
    rec.start()
    rec._total_samples += int(heard * SR)
    rec._started_at = time.monotonic() - took
    return rec


@pytest.mark.parametrize("took,heard,missing", [
    (20, 14, 6), (20, 18.5, 0), (3, 3.1, 0),
    (1200, 1198.5, 0),                  # a device clock a little slow
])
def test_the_recorder_knows_how_much_never_arrived(took, heard, missing):
    rec = _recording(took, heard)
    rec.stop()
    assert round(rec.missing_secs) == missing


def test_silence_from_the_stream_counts_sooner_while_recording():
    rec = _recording(5, 5)
    rec._last_callback_time -= 3
    assert rec.stream_health()[0]
    assert not rec.stream_health(mic_watch.QUIET_SECS)[0]
    rec._last_callback_time, rec._opened_at = 0.0, time.monotonic() - 3
    assert rec.stream_health(mic_watch.QUIET_SECS)[0]     # opening a headset takes a while


def test_a_watcher_does_not_reopen_what_a_later_recording_uses():
    rec = _recording(5, 5)
    rec._reopen = MagicMock()
    seen = rec.seen
    rec.stop()
    rec.start()
    rec.reopen_stream(seen)
    assert not rec._reopen.called
    rec.reopen_stream(rec.seen)
    rec._reopen.assert_called_once()


def test_words_from_before_the_shortcut_do_not_hide_a_dead_mic(told):
    vio, _, dec = _make_vio()
    dec.transcribe.return_value = "hello"
    vio.recorder._callback(np.full((SR, 1), 0.3, np.float32), SR, None, None)
    vio.on_hotkey()                     # and not one callback from here on
    vio._request_stop()
    _wait(lambda: not vio._output_pending())
    assert [t for t in told if t != "alert"] == ["VoiceIO: the microphone sent no audio"]


def test_a_silent_dictation_is_judged_by_its_own_audio(told, monkeypatch):
    """The next recording had begun, with nothing heard so far."""
    vio, _, dec = _make_vio()
    go = threading.Event()
    dec.transcribe.side_effect = lambda *a, **k: go.wait(5) and ""
    monkeypatch.setattr("voiceio.streaming.StreamingSession._worker_loop", lambda self: None)
    vio.on_hotkey()
    vio.recorder._callback(np.full((SR, 1), 0.3, np.float32), SR, None, None)
    vio._request_stop()
    vio._last_hotkey = 0
    vio.on_hotkey()
    assert not vio.recorder.heard_signal
    go.set()
    _wait(lambda: not vio._output_pending())
    assert told == []
    vio.cancel()


def test_the_end_says_how_much_is_missing(told):
    vio, _, dec = _make_vio()
    dec.transcribe.return_value = "hello"
    vio.on_hotkey()
    vio.recorder._callback(np.full((SR, 1), 0.3, np.float32), SR, None, None)
    vio.recorder._started_at -= 7
    vio._request_stop()
    _wait(lambda: not vio._output_pending())
    assert told == ["VoiceIO: about 6 s of your dictation are missing"]


# ── A hotkey left on ────────────────────────────────────────────────────

@pytest.mark.parametrize("wordless,heard,setting,stops", [
    (125, False, 20.0, True), (110, False, 20.0, False), (125, True, 20.0, False),
    (0, False, 20.0, False), (125, False, 0.0, False), (125, False, 300.0, False),
])
def test_a_recording_without_a_word_ends(told, wordless, heard, setting, stops):
    vio, _, _ = _make_vio()
    vio.cfg.audio.auto_stop_no_speech_secs = setting
    _Mic(vio, fails=0)
    vio.recorder.speech_spans = lambda: MagicMock(heard=heard)
    vio.on_hotkey()
    vio._session = MagicMock(wordless_secs=wordless)
    if stops:
        _wait(lambda: "VoiceIO stopped recording" in told)
        assert vio._state is not DaemonState.RECORDING
        _wait(lambda: not vio._output_pending())
    else:
        time.sleep(0.05)
        assert vio._state is DaemonState.RECORDING and told == []
        vio.cancel()


def test_the_session_knows_how_long_no_word_was_found():
    from fakes import FakeDecoder

    from voiceio.streaming import StreamingSession
    dec = FakeDecoder()
    rec = MagicMock(sample_rate=SR)
    s = StreamingSession(dec, MagicMock(), rec, generation=1)
    for secs, text, wordless in ((2, "", 2), (4, OSError("died"), 2), (6, "", 6),
                                 (8, "a word", 0), (10, "", 0)):
        rec.get_audio_so_far.return_value = np.full(secs * SR, 0.01, np.float32)
        dec.transcribe.side_effect = [text]
        s._last_decode_secs = 0
        s._transcribe_and_apply()
        assert s.wordless_secs == wordless


def test_the_length_limit_ends_a_recording_whose_stop_could_be_withdrawn(told):
    vio, _, _ = _make_vio()
    _Mic(vio, fails=0)
    vio.on_hotkey()
    rid = vio._recording
    vio._pending_stop = app._PendingStop(rid, 60, lambda pending: None)
    vio._on_auto_stop("max_duration", rid=rid)
    _wait(lambda: vio._state is not DaemonState.RECORDING)
    _wait(lambda: any("reached" in t for t in told))
    _wait(lambda: not vio._output_pending())
    said = len(told)
    vio._stop_at_limit(rid)             # over already
    assert len(told) == said


def test_a_muted_mic_is_told_once(told):
    vio, _, _ = _make_vio()
    _Mic(vio, fails=0)
    vio.on_hotkey()
    for _ in range(10):
        vio.recorder._callback(np.zeros((SR // 10, 1), np.float32), SR // 10, None, None)
    vio._on_auto_stop("no_speech", rid=vio._recording)
    _wait(lambda: vio._state is DaemonState.IDLE and not vio._output_pending())
    assert [t for t in told if "muted" in t] == ["VoiceIO: microphone is muted"]


def test_a_dead_mic_is_reopened_without_the_state_lock(monkeypatch):
    vio, _, _ = _make_vio()
    vio.on_hotkey()
    seen, locked = vio.recorder.seen, []
    monkeypatch.setattr(app.time, "sleep", lambda secs: None)
    monkeypatch.setattr(vio.recorder, "revive_stream",
                        lambda s: locked.append((s, vio._hotkey_lock.locked())))
    vio._mic.revive(vio._recording)
    assert locked == [(seen, False)]
    vio.cancel()


def test_a_revive_leaves_a_later_recording_alone(monkeypatch):
    rec = _recording(1, 1)
    seen, reopened = rec.seen, []
    monkeypatch.setattr(rec, "_reopen", lambda: reopened.append(1))
    rec.stop()
    rec.start()
    rec.revive_stream(seen)
    assert not reopened
    rec.revive_stream(rec.seen)
    assert reopened


def test_the_watcher_of_an_ended_recording_touches_no_other(told, monkeypatch):
    monkeypatch.setattr(mic_watch, "SESSION_CHECK_SECS", 0.0)
    vio, _, _ = _make_vio()
    mic, asked = _Mic(vio, fails=0), []
    vio._state, vio._recording = DaemonState.RECORDING, 1

    def away(wait=None):
        asked.append(1)
        if len(asked) == 2:             # slow: another recording began meanwhile
            vio._recording, mic.up = 2, False
        return ""
    monkeypatch.setattr(vio, "_away", away)
    vio._mic.watch(1)
    assert mic.tries == 0 and told == []
