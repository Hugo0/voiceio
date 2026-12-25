"""Microphone and audio-device lifecycle: bounded recordings and spool,
recording boundaries, stream lifetimes and recovery (audit F20-F29)."""
from __future__ import annotations

import datetime as dt
import logging
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from test_audio_devices import HYPERX, pa  # noqa: F401 — pa is a fixture

from voiceio import audio_devices, errorlog, feedback, recorder, spool
from voiceio.audio_source import AudioBuffer
from voiceio.config import AudioConfig
from voiceio.idle_audio import IdleAudio
from voiceio.recorder import AudioRecorder

SR = 16000
CHUNK = 1600   # 100 ms


def _rec(**kw) -> AudioRecorder:
    cfg = dict(prebuffer_secs=1.0, auto_stop_silence_secs=0, auto_stop_no_speech_secs=0)
    cfg.update(kw)
    rec = AudioRecorder(AudioConfig(**cfg))
    rec._stream = MagicMock()
    return rec


def _feed(rec, value: float, chunks: int = 1, *, cb=None):
    for _ in range(chunks):
        (cb or rec._callback)(np.full((CHUNK, 1), value, np.float32), CHUNK, None, None)


def _noise(rec, chunks: int, rms: float = 0.001):
    rng = np.random.default_rng(0)
    for _ in range(chunks):
        data = (rng.standard_normal((CHUNK, 1)) * rms).astype(np.float32)
        rec._callback(data, CHUNK, None, None)


# ── F20: bounded recording, buffers and spool ───────────────────────────────

def test_steady_room_noise_still_ends_at_the_length_cap(monkeypatch):
    """Noise above the signal floor but below speech: neither the silence nor
    the muted-mic auto-stop can fire. The length cap does, and the take is
    kept (stopped and decoded like any other)."""
    rec = _rec(auto_stop_silence_secs=1.0, auto_stop_no_speech_secs=1.0,
               max_recording_secs=2)
    reasons = []
    rec.start()
    rec.set_on_auto_stop(reasons.append)
    _noise(rec, 30)
    assert reasons == ["max_duration"]
    audio = rec.stop()
    assert audio is not None and len(audio) >= 2 * SR


def test_audio_past_the_grace_is_neither_buffered_nor_spooled(monkeypatch):
    monkeypatch.setattr(recorder, "MAX_RECORDING_GRACE_SECS", 1)
    rec = _rec(prebuffer_secs=0, max_recording_secs=1)
    tapped = []
    rec.start(tap=lambda c: tapped.append(len(c)))
    _noise(rec, 60)            # 6 s, never stopped (no auto-stop callback)
    audio = rec.stop()
    assert len(audio) == 2 * SR
    assert sum(tapped) == 2 * SR


def test_max_recording_secs_is_in_the_schema_and_validated(caplog):
    assert AudioConfig().max_recording_secs == 1800
    assert AudioConfig(max_recording_secs=0).max_recording_secs == 0     # no limit
    with caplog.at_level(logging.WARNING):
        assert AudioConfig(max_recording_secs=-5).max_recording_secs == 1800
        assert AudioConfig(max_recording_secs="long").max_recording_secs == 1800
    assert "audio.max_recording_secs" in caplog.text


def test_max_recording_secs_is_read_from_config_toml(tmp_path):
    from voiceio import config
    path = tmp_path / "config.toml"
    path.write_text("[audio]\nmax_recording_secs = 600\n")
    cfg = config.load(path)
    assert cfg.audio.max_recording_secs == 600
    assert AudioRecorder(cfg.audio)._max_samples == 600 * SR


def test_a_sample_rate_other_than_16k_is_refused_with_a_clear_message(caplog):
    with caplog.at_level(logging.WARNING):
        cfg = AudioConfig(sample_rate=44100)
    assert cfg.sample_rate == 16000
    assert "audio.sample_rate = 44100 is not supported" in caplog.text
    assert "16000" in caplog.text
    caplog.clear()
    AudioConfig(sample_rate=16000)
    assert "sample_rate" not in caplog.text


@pytest.mark.parametrize("secs,label", [(1800, "30 min"), (600, "10 min"), (90, "1.5 min"),
                                        (45, "45 s")])
def test_the_length_cap_stop_says_so(monkeypatch, secs, label):
    from voiceio.app import VoiceIO
    from voiceio.config import Config
    vio = VoiceIO.__new__(VoiceIO)
    vio.cfg = Config(audio=AudioConfig(max_recording_secs=secs))
    vio.recorder = MagicMock()
    stops, ended = [], True
    monkeypatch.setattr(vio, "_request_stop", lambda rid, at_limit: stops.append(rid) or ended, raising=False)
    notes = []
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: notes.append((title, body)))
    vio._on_auto_stop("max_duration", rid=3)
    for _ in range(100):
        if notes:
            break
        time.sleep(0.01)
    assert notes == [(f"VoiceIO: recording reached {label}", "Stopped and transcribed.")]
    ended = False                       # over already: nothing to say
    vio._stop_at_limit(3)
    assert stops == [3, 3] and len(notes) == 1


def test_audio_buffer_growth_stops_at_its_cap_and_clear_shrinks_it():
    buf = AudioBuffer(100, max_samples=150)
    buf.append(np.zeros(120, np.float32))
    assert len(buf._buf) == 150          # not doubled to 200
    buf.append(np.zeros(100, np.float32))
    assert len(buf) == 220               # past the cap still fits
    buf.clear()
    assert len(buf._buf) == 100


def test_stop_does_not_copy_the_recording():
    rec = _rec(prebuffer_secs=0)
    rec.start()
    _noise(rec, 10)
    backing = rec._audio._buf
    audio = rec.stop()
    assert np.shares_memory(audio, backing)
    assert not np.shares_memory(rec._audio._buf, backing)


def test_a_stalled_spool_writer_stops_spooling_and_keeps_the_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(spool, "MAX_PENDING_BYTES", 4096)
    s = spool.Spool(tmp_path)
    s.begin(1, SR)
    s.write(1, np.full(100, 0.1, np.float32))     # 400 bytes: fits
    s.write(1, np.zeros(2000, np.float32))        # 8000 bytes: over the cap
    s.write(1, np.full(10, 0.3, np.float32))      # after a gap: never spooled
    s.flush()
    audio = np.fromfile(s.path(1, SR), dtype=np.float32)
    assert len(audio) == 100 and np.all(audio == np.float32(0.1))
    assert s._pending == 0
    s.begin(2, SR)                                # a new recording spools again
    s.write(2, np.ones(10, np.float32))
    s.flush()
    assert len(np.fromfile(s.path(2, SR), dtype=np.float32)) == 10


def test_a_spool_file_stops_growing_at_its_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(spool, "MAX_FILE_SECS", 0.01)   # 160 samples
    s = spool.Spool(tmp_path)
    s.begin(1, SR)
    for _ in range(5):
        s.write(1, np.ones(100, np.float32))
    s.flush()
    assert len(np.fromfile(s.path(1, SR), dtype=np.float32)) == 160


def test_the_spool_keeps_the_newest_within_count_and_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(spool, "_alive", lambda pid: False)
    monkeypatch.setattr(spool, "MAX_ORPHANS", 3)
    audio = np.zeros(SR * 2, np.float32).tobytes()
    for i in range(5):
        p = tmp_path / f"recording-99999{i}-1-16000.f32"
        p.write_bytes(audio)
        os.utime(p, (1000 + i, 1000 + i))
    s = spool.Spool(tmp_path)
    assert sorted(p.name[15] for p in s.over_cap()) == ["0", "1"]
    s.begin(1, SR, np.ones(SR, np.float32))             # still in use: neither counted nor over
    s.begin(2, SR, np.ones(SR, np.float32))
    s.keep(2)
    assert sorted(p.name[15] for p in s.over_cap()) == ["0", "1", "2"]

    monkeypatch.setattr(spool, "MAX_ORPHAN_BYTES", 1)   # the newest always stays
    assert sorted(p.name[15] for p in s.over_cap()) == ["0", "1", "2", "3", "4"]


# ── F21 / F22: recording boundaries ─────────────────────────────────────────

def test_cancelled_speech_never_reaches_the_next_prebuffer():
    rec = _rec()
    rec.start()
    _feed(rec, 0.5, 10)        # speech, then cancel
    rec.stop()
    _feed(rec, 0.01, 1)        # 100 ms after the cancel
    got = []
    rec.start(tap=got.append)
    assert rec._audio.view().tolist() == [np.float32(0.01)] * CHUNK
    assert [len(c) for c in got] == [CHUNK]


class _BlockingVad:
    """is_speech blocks the audio thread until released, then says speech."""

    def __init__(self):
        self.entered, self.release = threading.Event(), threading.Event()
        self.block = False

    def is_speech(self, data):
        if self.block:
            self.entered.set()
            self.release.wait(2)
        return True

    def reset(self):
        pass


def test_a_callback_in_flight_across_stop_and_start_never_updates_the_new_take():
    vad = _BlockingVad()
    rec = AudioRecorder(AudioConfig(prebuffer_secs=0, auto_stop_silence_secs=0,
                                    auto_stop_no_speech_secs=0), vad=vad)
    rec._stream = MagicMock()
    rec.start()
    vad.block = True
    t = threading.Thread(target=_feed, args=(rec, 0.5))
    t.start()
    assert vad.entered.wait(2)
    rec.stop()
    vad.block = False
    rec.start()                       # the next take
    vad.release.set()
    t.join(2)
    assert not rec._heard_speech
    assert not rec.speech_spans().heard
    assert len(rec._audio) == 0


def test_a_late_callback_after_stop_appends_nothing():
    rec = _rec(prebuffer_secs=0)
    rec.start()
    _feed(rec, 0.2, 5)
    audio = rec.stop()
    _feed(rec, 0.3, 1)
    assert len(audio) == 5 * CHUNK and len(rec._audio) == 0


# ── F23: health checks vs stream closure ────────────────────────────────────

class _ClosingStream:
    """A stream another thread closes between two of the health check's reads."""

    def __init__(self, rec):
        self._rec = rec

    @property
    def closed(self):
        self._rec._stream = None     # the concurrent close
        return False

    active = True
    stopped = False


def test_health_check_reads_one_stream_even_if_it_is_replaced_meanwhile():
    rec = _rec()
    rec._stream = _ClosingStream(rec)
    ok, _ = rec.stream_health()        # used to raise AttributeError on None
    assert ok


def test_a_portaudio_query_failure_is_an_unhealthy_stream():
    rec = _rec()

    class Broken:
        closed, stopped = False, False

        @property
        def active(self):
            raise RuntimeError("PortAudio: invalid stream pointer")
    rec._stream = Broken()
    assert rec.stream_health() == (False, "stream query failed (RuntimeError)")


def test_health_check_does_not_wait_out_an_open_or_close(monkeypatch):
    rec = _rec()
    monkeypatch.setattr(AudioRecorder, "_HEALTH_LOCK_SECS", 0.05)
    held, done = threading.Event(), threading.Event()

    def closer():
        with rec._stream_lock:
            held.set()
            done.wait(2)
    t = threading.Thread(target=closer)
    t.start()
    held.wait(2)
    t0 = time.monotonic()
    assert rec.stream_health() == (True, "")
    assert time.monotonic() - t0 < 1
    done.set()
    t.join()


# ── F24: verified mic recovery ──────────────────────────────────────────────

def test_a_failed_revive_does_not_read_as_recovered(monkeypatch):
    rec = _rec()
    rec.start()
    _feed(rec, 0.3, 2)
    _feed(rec, 0.0, 11)                # 1.1 s of exact zeros: dead stream
    monkeypatch.setattr(rec, "_reopen", MagicMock(side_effect=OSError("unplugged")))
    with pytest.raises(OSError):
        rec.revive_stream()
    assert rec.silent_signal_secs >= 1.0


def test_a_revived_stream_with_no_callbacks_is_not_recovered(monkeypatch):
    rec = _rec()
    rec.start()
    _feed(rec, 0.3, 2)
    _feed(rec, 0.0, 11)
    monkeypatch.setattr(rec, "_reopen", lambda: None)
    rec.revive_stream()
    rec._revived_at -= 1.5             # the daemon's 1.5 s wait, no callback
    assert rec.silent_signal_secs >= 1.0
    _feed(rec, 0.2, 1)                 # fresh signal from the new stream
    assert rec.silent_signal_secs == 0.0


# ── F25: abandoned streams ──────────────────────────────────────────────────

class _CapturingStream:
    made: list = []

    def __init__(self, callback=None, **kw):
        self.callback = callback
        self.active, self.stopped, self.closed = False, True, False
        _CapturingStream.made.append(self)

    def start(self):
        self.active, self.stopped = True, False

    def stop(self):
        self.active, self.stopped = False, True

    def close(self):
        self.closed = True


def test_a_retired_streams_callbacks_touch_nothing(monkeypatch):
    _CapturingStream.made = []
    monkeypatch.setattr("voiceio.recorder.sd", SimpleNamespace(InputStream=_CapturingStream))
    rec = AudioRecorder(AudioConfig(prebuffer_secs=0, auto_stop_silence_secs=0,
                                    auto_stop_no_speech_secs=0))
    rec.open_stream()
    rec.close_stream()                 # (or abandoned to a stop that hangs)
    rec.open_stream()
    old, new = (s.callback for s in _CapturingStream.made)
    rec.start()
    rec._last_callback_time = 0.0
    _feed(rec, 0.4, 1, cb=old)
    assert len(rec._audio) == 0 and rec._last_callback_time == 0.0
    _feed(rec, 0.2, 1, cb=new)
    assert len(rec._audio) == CHUNK and rec._last_callback_time > 0
    rec.stop()


# ── F26: every wait in audio recovery is bounded ────────────────────────────

class _StuckWriteStream:
    latency, samplerate = 0.08, 44100

    def __init__(self):
        self.writing, self.release = threading.Event(), threading.Event()

    def write(self, data):
        self.writing.set()
        self.release.wait(5)

    def stop(self):
        pass

    def close(self):
        pass


def test_a_cue_write_stuck_in_portaudio_does_not_block_its_close(monkeypatch):
    monkeypatch.setattr(audio_devices, "CLOSE_TIMEOUT_SECS", 0.1)
    monkeypatch.setattr(audio_devices, "_in_flight", {})
    now = [1000.0]
    monkeypatch.setattr(audio_devices, "_clock", lambda: now[0])
    stream = _StuckWriteStream()
    monkeypatch.setattr(feedback, "_stream", stream)
    monkeypatch.setitem(feedback._sounds, "start", np.zeros((10, 1), np.int16))
    writer = threading.Thread(target=feedback._play_sync, args=("start",), daemon=True)
    writer.start()
    assert stream.writing.wait(2)
    t0 = time.monotonic()
    assert feedback.close_cue_stream() is False       # left open, not waited on
    assert time.monotonic() - t0 < 2
    now[0] += 1                                       # the write is overdue
    assert audio_devices.stuck()
    # A refresh now must not terminate PortAudio under the write.
    reinit = MagicMock()
    monkeypatch.setattr(audio_devices, "_reinitialize", reinit)
    assert audio_devices.refresh() is False
    reinit.assert_not_called()
    stream.release.set()
    writer.join(2)
    assert not audio_devices.stuck()


def test_a_portaudio_reinit_that_never_returns_restarts_the_daemon(monkeypatch):
    monkeypatch.setattr(audio_devices, "OPEN_TIMEOUT_SECS", 0.1)
    hang = threading.Event()
    monkeypatch.setattr(audio_devices, "_reinitialize", lambda: hang.wait(5))

    class Restarted(BaseException):   # the real one never returns
        pass

    def restart(why):
        raise Restarted(why)
    monkeypatch.setattr(audio_devices, "restart_daemon", restart)
    with pytest.raises(Restarted):
        audio_devices.refresh()
    hang.set()
    assert not audio_devices._refreshing


# ── F27: cold wake re-resolves the default input ────────────────────────────

def test_a_cold_wake_opens_the_new_default_not_the_parked_one(pa, monkeypatch):  # noqa: F811
    rec = AudioRecorder(AudioConfig(prebuffer_secs=0.5, auto_stop_silence_secs=0,
                                    auto_stop_no_speech_secs=0))
    pol = IdleAudio("never", 5.0, recorder=rec, cues=lambda: False,
                    lock=threading.Lock(), can_close=lambda: True,
                    on_battery=lambda: False)
    pol.ensure_open()
    assert rec._stream.device == 0
    rec.park()
    monkeypatch.setattr(audio_devices, "_last_refresh", float("-inf"))  # parked a while
    pa.plug(HYPERX, default=2)          # USB mic plugged in, now the default
    assert pol.ensure_open()
    assert rec._stream.device == 2
    rec.close_stream()


# ── F28: no pre-buffer, no false zombie ─────────────────────────────────────

def test_prebuffer_off_is_not_a_zombie_and_tracks_live_signal():
    rec = _rec(prebuffer_secs=0)
    rec._opened_at = time.monotonic() - 5
    assert not rec.is_zombie()          # no callbacks yet: can't judge
    _feed(rec, 0.01, 1)                 # live signal
    assert rec.has_signal()
    assert not rec.is_zombie()
    rec._last_signal_time -= 2          # callbacks go on, but only zeros
    _feed(rec, 0.0, 1)
    assert not rec.has_signal()
    assert rec.is_zombie()


# ── F29: capture is always 16 kHz ───────────────────────────────────────────

def test_a_non_16k_config_still_captures_and_reports_16k(monkeypatch, caplog):
    _CapturingStream.made = []
    rates = []

    def stream(samplerate=None, **kw):
        rates.append(samplerate)
        return _CapturingStream(**kw)
    monkeypatch.setattr("voiceio.recorder.sd", SimpleNamespace(InputStream=stream))
    with caplog.at_level(logging.WARNING, "voiceio.recorder"):
        rec = AudioRecorder(AudioConfig(sample_rate=48000))
    assert rec.sample_rate == 16000 and "48000" in caplog.text
    rec.open_stream()
    assert rates == [16000]
    rec.close_stream()


# ── 'last error' categories, without anything personal ──────────────────────

NOW = dt.datetime(2026, 11, 5, 15, 0, 0)


@pytest.mark.parametrize("category", audio_devices.REPORT_CATEGORIES)
def test_an_audio_devices_error_reports_its_fixed_category(tmp_path, category):
    log = tmp_path / "voiceio.log"
    log.write_text(f"2026-11-05 14:30:00,000 voiceio.audio_devices ERROR {category}: "
                   "the mic stream stop of 'Hugo's AirPods' has not returned\n")
    got = errorlog.last_error(log, tmp_path / "none", now=NOW)
    assert got == f"logged by voiceio.audio_devices: {category} (30 min ago)"
    assert "AirPods" not in got and "Hugo" not in got


def test_an_unknown_message_or_logger_gets_no_category(tmp_path):
    log = tmp_path / "voiceio.log"
    log.write_text("2026-11-05 14:30:00,000 voiceio.recorder ERROR stream close timed out: x\n"
                   "2026-11-05 14:31:00,000 voiceio.audio_devices ERROR my secret words\n")
    got = errorlog.last_error(log, tmp_path / "none", now=NOW)
    assert got == "logged by voiceio.audio_devices (29 min ago)"


def test_an_abandoned_stop_logs_its_category(monkeypatch, caplog):
    monkeypatch.setattr(audio_devices, "CLOSE_TIMEOUT_SECS", 0.05)
    monkeypatch.setattr(audio_devices, "_stuck", [])
    release = threading.Event()
    stream = SimpleNamespace(stop=lambda: release.wait(2), close=lambda: None)
    with caplog.at_level(logging.ERROR, "voiceio.audio_devices"):
        assert audio_devices.stop_and_close(stream, "mic") is False
    release.set()
    msg = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR][0]
    assert msg.startswith(audio_devices.CATEGORY_CLOSE_TIMEOUT + ":")
    deadline = time.monotonic() + 2
    while audio_devices._stuck and time.monotonic() < deadline:
        time.sleep(0.01)
