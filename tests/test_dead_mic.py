"""A mic stream that dies mid-recording is reopened, not recorded to the end.

The real failure: after a suspend/resume the stream delivered 2 s of audio,
then 102 s of exact zeros; the whole dictation was lost.
"""
from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch

import numpy as np

from voiceio import power
from voiceio.config import AudioConfig
from voiceio.mic_watch import MicWatch
from voiceio.recorder import AudioRecorder


def _recorder() -> AudioRecorder:
    rec = AudioRecorder(AudioConfig(sample_rate=16000, prebuffer_secs=0.5,
                                    auto_stop_silence_secs=0, auto_stop_no_speech_secs=0))
    rec._stream = MagicMock()
    return rec


def _feed(rec: AudioRecorder, value: float, secs: float) -> None:
    for _ in range(int(secs * 16000 / 1600)):
        rec._callback(np.full((1600, 1), value, dtype=np.float32), 1600, None, None)


def _armed(rec: AudioRecorder) -> threading.Event:
    fired = threading.Event()
    rec.set_on_dead_stream(fired.set)
    return fired


def _drain_revive_threads() -> None:
    for t in threading.enumerate():
        if t.name == "revive-mic":
            t.join(timeout=2)


def test_zeros_after_real_audio_fire_once():
    rec = _recorder()
    rec.start()
    fired = _armed(rec)
    _feed(rec, 0.02, 1.0)
    _feed(rec, 0.0, 1.2)
    assert fired.wait(2)
    _drain_revive_threads()
    fired.clear()
    _feed(rec, 0.0, 1.2)            # still reviving: not fired again
    _drain_revive_threads()
    assert not fired.is_set()


def test_a_mic_silent_from_the_start_is_left_to_the_muted_check():
    rec = _recorder()
    rec.start()
    fired = _armed(rec)
    _feed(rec, 0.0, 2.0)
    _drain_revive_threads()
    assert not fired.is_set()


def test_quiet_room_noise_is_not_a_dead_stream():
    rec = _recorder()
    rec.start()
    fired = _armed(rec)
    _feed(rec, 0.02, 0.5)
    _feed(rec, 0.0005, 3.0)        # a working mic's silence is never exact zero
    _drain_revive_threads()
    assert not fired.is_set()


def test_revive_reopens_and_allows_at_most_two_attempts():
    rec = _recorder()
    rec.start()
    with patch.object(rec, "open_stream") as opened, patch.object(rec, "close_stream"):
        for expected in (True, True, False):
            fired = _armed(rec)
            _feed(rec, 0.02, 0.2)
            _feed(rec, 0.0, 1.2)
            if expected:
                assert fired.wait(2.0)
                _drain_revive_threads()
                rec.revive_stream()
            else:
                _drain_revive_threads()
                assert not fired.is_set()
        assert opened.call_count == 2
    assert rec.is_recording


def test_a_source_with_a_noise_gate_is_neither_dead_nor_a_zombie(monkeypatch):
    """It sends exact zeros whenever nobody speaks. Each start reopened it, and
    so did the pauses of each dictation."""
    asleep = [0.0]
    monkeypatch.setattr(power, "asleep_secs", lambda: asleep[0])
    rec = _recorder()
    _feed(rec, 0.02, 1.0)
    _feed(rec, 0.0, 2.0)
    assert rec.is_zombie()              # sound, then zeros: a dead one looks the same
    for _ in range(2):
        _feed(rec, 0.02, 1.0)
        _feed(rec, 0.0, 2.0)
    assert rec.goes_silent and not rec.is_zombie()
    rec.start()
    fired = _armed(rec)
    _feed(rec, 0.02, 1.0)
    _feed(rec, 0.0, 3.0)
    _drain_revive_threads()
    assert not fired.is_set()
    _feed(rec, 0.0, 8.0)                # no pause is that long
    assert fired.wait(2)
    rec.stop()
    _feed(rec, 0.0, 1.0)
    assert not rec.is_zombie()
    asleep[0] = 60.0                    # a suspend may have killed it
    assert rec.is_zombie()


def test_a_muted_or_dying_mic_does_not_pass_for_a_noise_gate():
    rec = _recorder()
    _feed(rec, 0.02, 1.0)
    for _ in range(5):                  # word gaps, and one long silence
        _feed(rec, 0.0, 0.3)
        _feed(rec, 0.02, 0.3)
    _feed(rec, 0.0, 60.0)
    assert not rec.goes_silent and rec.is_zombie()


def test_daemon_revives_and_warns_only_when_still_dead():
    recorder = MagicMock(silent_signal_secs=0.0)
    mic = MicWatch(recorder, MagicMock(), MagicMock(), recording=lambda rid: rid == 7, stop=MagicMock(),
                   away=lambda: "", wordless=lambda: None, closing=threading.Event())
    with patch("voiceio.mic_watch.time.sleep"), patch("voiceio.feedback.notify") as notify:
        mic.revive(7)
        recorder.revive_stream.assert_called_once()
        notify.assert_not_called()
        recorder.silent_signal_secs = 1.5
        mic.revive(7)
        notify.assert_called_once()
        mic.revive(8)              # a later recording: not ours to touch
        assert recorder.revive_stream.call_count == 2
