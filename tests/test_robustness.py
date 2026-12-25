"""Tests for robustness features: stream health, tray watchdog, audio backoff."""
from __future__ import annotations

import sys
import threading
import time
from unittest.mock import MagicMock, patch

from fakes import FakeDecoder

import numpy as np
import pytest
from voiceio.config import Config


# ---------------------------------------------------------------------------
# Helpers (same pattern as test_app_wiring.py)
# ---------------------------------------------------------------------------

def _make_vio(mock_decoder=None):
    """Create a VoiceIO instance with mocked backends."""
    mock_hotkey = MagicMock()
    mock_hotkey.name = "socket"
    mock_typer = MagicMock()
    mock_typer.name = "clipboard"
    if mock_decoder is None:
        mock_decoder = FakeDecoder()

    with patch("voiceio.app.hotkey_chain.select", return_value=mock_hotkey), \
         patch("voiceio.app.typer_chain.select", return_value=mock_typer), \
         patch("voiceio.app.build_decoder", return_value=mock_decoder), \
         patch("voiceio.app.plat.detect") as mock_detect:
        mock_detect.return_value = MagicMock(display_server="wayland", desktop="gnome")

        from voiceio.app import VoiceIO
        vio = VoiceIO(Config())
        mock_stream = MagicMock()
        mock_stream.active = True
        mock_stream.closed = False
        mock_stream.stopped = False
        vio.recorder._stream = mock_stream
        vio.recorder._last_callback_time = time.monotonic()
        return vio, mock_typer, mock_decoder


def _feed_audio(vio, chunks=20):
    """Feed fake audio data into the recorder."""
    for _ in range(chunks):
        data = np.full((1024, 1), 0.3, dtype=np.float32)
        vio.recorder._callback(data, 1024, None, None)


def _allow_stop(vio):
    """Set timestamps far back so debounce allows stop."""
    vio._record_start = time.monotonic() - 5.0
    vio._last_hotkey = time.monotonic() - 5.0


def _make_recorder():
    """Create a standalone AudioRecorder with mocked dependencies."""
    cfg = MagicMock()
    cfg.sample_rate = 16000
    cfg.device = "default"
    cfg.prebuffer_secs = 1.0
    cfg.silence_threshold = 0.01
    cfg.silence_duration = 0.6
    cfg.auto_stop_silence_secs = 5.0
    cfg.auto_stop_no_speech_secs = 20.0

    with patch("voiceio.recorder.sd"):
        from voiceio.recorder import AudioRecorder
        vad = MagicMock()
        vad.is_speech.return_value = False
        rec = AudioRecorder(cfg, vad=vad)
    return rec


class TestAutoStop:
    """Auto-stop distinguishes 'spoke then paused' from 'nothing ever heard'."""

    def _feed(self, rec, secs, *, speech, amplitude=0.0):
        """Drive _callback with `secs` of audio.

        speech       → what the (mocked) VAD reports (is_speech).
        amplitude    → raw sample level; 0.0 = digital silence (muted mic),
                       >1e-4 = a real audio signal reaching the mic.
        """
        rec._vad.is_speech.return_value = speech
        frames = int(secs * rec.sample_rate)
        data = np.full((frames, 1), amplitude, dtype=np.float32)
        rec._callback(data, frames, None, None)

    def test_muted_mic_fires_no_speech_reason(self):
        rec = _make_recorder()
        rec._recording = True
        fired = []
        rec.set_on_auto_stop(lambda reason: fired.append(reason))
        # 21s of digital zeros — a muted / dead mic.
        self._feed(rec, 21, speech=False, amplitude=0.0)
        assert fired == ["no_speech"]

    def test_real_audio_vad_misses_does_not_autostop(self):
        """Regression: real audio the VAD fails to flag as speech must NOT be
        cut off. This is the 0.9.3 bug — a 20s dictation the Silero VAD scored
        as silence auto-stopped mid-sentence."""
        rec = _make_recorder()
        rec._recording = True
        fired = []
        rec.set_on_auto_stop(lambda reason: fired.append(reason))
        # 25s of clearly-present audio, but the VAD never calls it speech.
        self._feed(rec, 25, speech=False, amplitude=0.05)
        assert fired == []  # signal is present → neither auto-stop fires

    def test_no_speech_does_not_fire_early(self):
        rec = _make_recorder()
        rec._recording = True
        fired = []
        rec.set_on_auto_stop(lambda reason: fired.append(reason))
        self._feed(rec, 10, speech=False, amplitude=0.0)  # below the 20s threshold
        assert fired == []

    def test_speech_then_silence_fires_silence_reason(self):
        rec = _make_recorder()
        rec._recording = True
        fired = []
        rec.set_on_auto_stop(lambda reason: fired.append(reason))
        self._feed(rec, 1, speech=True)    # heard speech → _heard_speech
        self._feed(rec, 6, speech=False)   # 6s silence ≥ 5s auto_stop
        assert fired == ["silence"]

    def test_single_fire(self):
        """Callback is cleared on fire — a later chunk must not re-trigger."""
        rec = _make_recorder()
        rec._recording = True
        fired = []
        rec.set_on_auto_stop(lambda reason: fired.append(reason))
        self._feed(rec, 21, speech=False)
        self._feed(rec, 21, speech=False)
        assert fired == ["no_speech"]


class TestAutoStopNotification:
    """The app surfaces a 'no_speech' auto-stop; a plain 'silence' one is quiet."""

    def test_no_speech_muted_mic_notifies(self):
        vio, _, _ = _make_vio()
        vio.recorder.has_signal = MagicMock(return_value=False)  # all zeros = muted
        with patch("voiceio.feedback.notify") as notify:
            vio._on_auto_stop("no_speech")
        assert notify.called
        assert "mute" in " ".join(notify.call_args[0]).lower()

    def test_no_speech_with_signal_notifies_generic(self):
        vio, _, _ = _make_vio()
        vio.recorder.has_signal = MagicMock(return_value=True)  # mic works, user quiet
        with patch("voiceio.feedback.notify") as notify:
            vio._on_auto_stop("no_speech")
        assert notify.called
        assert "mute" not in " ".join(notify.call_args[0]).lower()

    def test_normal_silence_is_quiet(self):
        vio, _, _ = _make_vio()
        with patch("voiceio.feedback.notify") as notify:
            vio._on_auto_stop("silence")
        assert not notify.called


class TestNothingCapturedWarning:
    """A muted mic must be reported when the recording ENDS — the moment the
    user looks for text and finds none — however it was stopped."""

    def test_warns_when_no_signal_and_no_text(self):
        vio, _, _ = _make_vio()
        vio.recorder._heard_signal = False
        with patch("voiceio.feedback.notify") as notify:
            vio._warn_if_nothing_captured("", vio._generation)
        assert notify.called
        assert "mute" in " ".join(notify.call_args[0]).lower()
        assert notify.call_args.kwargs.get("urgent") is True  # must persist

    def test_quiet_when_text_was_produced(self):
        vio, _, _ = _make_vio()
        vio.recorder._heard_signal = False
        with patch("voiceio.feedback.notify") as notify:
            vio._warn_if_nothing_captured("[voice] hello there", vio._generation)
        assert not notify.called

    def test_quiet_when_mic_had_signal(self):
        """Mic works, user just said nothing — not a fault, stay quiet."""
        vio, _, _ = _make_vio()
        vio.recorder._heard_signal = True
        with patch("voiceio.feedback.notify") as notify:
            vio._warn_if_nothing_captured("", vio._generation)
        assert not notify.called

    def test_superseded_generation_does_not_warn(self):
        """A newer recording owns the recorder — don't judge this take by it."""
        vio, _, _ = _make_vio()
        vio.recorder._heard_signal = False
        with patch("voiceio.feedback.notify") as notify:
            vio._warn_if_nothing_captured("", vio._generation - 1)
        assert not notify.called

    def test_warns_stream_stalled_when_zero_callbacks_arrived(self):
        """A recording that received zero audio callbacks is a stalled stream,
        not a muted mic — tell the user the truth."""
        vio, _, _ = _make_vio()
        vio.recorder._stream = MagicMock()
        vio.recorder.start()
        vio.recorder.stop()  # zero _callback() calls during the recording
        assert vio.recorder.stream_was_stalled is True
        with patch("voiceio.feedback.notify") as notify:
            vio._warn_if_nothing_captured("", vio._generation)
        assert notify.called
        msg = " ".join(notify.call_args[0]).lower()
        assert "stalled" in msg
        assert "muted" not in msg
        assert notify.call_args.kwargs.get("urgent") is True

    def test_warns_stream_stalled_on_mid_recording_stall(self):
        """A recording that got an early callback and then stalled mid-take
        (> _HEARTBEAT_TIMEOUT) must also report stalled, not muted."""
        vio, _, _ = _make_vio()
        vio.recorder._stream = MagicMock()
        vio.recorder.start()
        vio.recorder._recording_callbacks = 2
        vio.recorder._last_callback_time = time.monotonic() - 9.0
        vio.recorder.stop()
        assert vio.recorder.stream_was_stalled is True
        with patch("voiceio.feedback.notify") as notify:
            vio._warn_if_nothing_captured("", vio._generation)
        assert notify.called
        msg = " ".join(notify.call_args[0]).lower()
        assert "stalled" in msg
        assert "muted" not in msg

    def test_preflight_stalled_detects_zero_callback_open_stream(self):
        """An open stream with zero callbacks for >= 0.5s is caught before the
        5s stream_health() grace window expires."""
        vio, _, _ = _make_vio()
        vio.recorder._stream = MagicMock()
        vio.recorder._opened_at = time.monotonic() - 1.5
        vio.recorder._last_callback_time = 0.0
        assert vio.recorder.preflight_stalled() is True

        vio.recorder._last_callback_time = time.monotonic()
        assert vio.recorder.preflight_stalled() is False


# ===========================================================================
# 1. stream_health() tests
# ===========================================================================

class TestStreamHealth:
    def test_healthy_stream(self):
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.active = True
        mock_stream.closed = False
        mock_stream.stopped = False
        rec._stream = mock_stream
        rec._last_callback_time = time.monotonic()

        ok, reason = rec.stream_health()
        assert ok is True
        assert reason == ""

    def test_stream_is_none(self):
        rec = _make_recorder()
        rec._stream = None

        ok, reason = rec.stream_health()
        assert ok is False
        assert reason == "stream is None"

    def test_stream_closed(self):
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.closed = True
        rec._stream = mock_stream

        ok, reason = rec.stream_health()
        assert ok is False
        assert reason == "stream closed"

    def test_stream_not_active(self):
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.closed = False
        mock_stream.active = False
        rec._stream = mock_stream

        ok, reason = rec.stream_health()
        assert ok is False
        assert reason == "stream not active"

    def test_stream_stopped(self):
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.closed = False
        mock_stream.active = True
        mock_stream.stopped = True
        rec._stream = mock_stream

        ok, reason = rec.stream_health()
        assert ok is False
        assert reason == "stream stopped"

    def test_stale_heartbeat(self):
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.active = True
        mock_stream.closed = False
        mock_stream.stopped = False
        rec._stream = mock_stream
        # Set heartbeat to 10 seconds ago (exceeds _HEARTBEAT_TIMEOUT of 5s)
        rec._last_callback_time = time.monotonic() - 10.0

        ok, reason = rec.stream_health()
        assert ok is False
        assert "no audio callback for" in reason

    def test_healthy_with_no_heartbeat_yet(self):
        """Before any callback fires, heartbeat is 0.0 — should be healthy."""
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.active = True
        mock_stream.closed = False
        mock_stream.stopped = False
        rec._stream = mock_stream
        rec._last_callback_time = 0.0  # never set

        ok, reason = rec.stream_health()
        assert ok is True
        assert reason == ""

    def test_never_fired_stream_becomes_unhealthy_after_timeout(self):
        """A stream that opened >5s ago and never fired a single callback is dead."""
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.active = True
        mock_stream.closed = False
        mock_stream.stopped = False
        rec._stream = mock_stream
        rec._last_callback_time = 0.0

        # Freshly opened: still healthy while warming up.
        rec._opened_at = time.monotonic()
        assert rec.stream_health() == (True, "")

        # Opened 10s ago with zero callbacks: watchdog must reopen it.
        rec._opened_at = time.monotonic() - 10.0
        ok, reason = rec.stream_health()
        assert ok is False
        assert "since open" in reason


# ===========================================================================
# 2. has_signal() tests
# ===========================================================================

class TestHasSignal:
    def test_empty_ring_buffer(self):
        rec = _make_recorder()
        # Ring buffer is empty by default (no audio fed)
        assert rec.has_signal() is False

    def test_all_zeros(self):
        rec = _make_recorder()
        # Feed silent audio (all zeros)
        silent = np.zeros((1024, 1), dtype=np.float32)
        rec._ring.append(silent)

        assert rec.has_signal() is False

    def test_real_audio(self):
        rec = _make_recorder()
        # Feed audio with real signal
        audio = np.full((1024, 1), 0.05, dtype=np.float32)
        rec._ring.append(audio)

        assert rec.has_signal() is True

    def test_barely_above_threshold(self):
        """Signal just above 1e-4 threshold should be detected."""
        rec = _make_recorder()
        audio = np.full((1024, 1), 2e-4, dtype=np.float32)
        rec._ring.append(audio)

        assert rec.has_signal() is True

    def test_barely_below_threshold(self):
        """Signal at exactly 1e-4 or below should not be detected."""
        rec = _make_recorder()
        audio = np.full((1024, 1), 1e-5, dtype=np.float32)
        rec._ring.append(audio)

        assert rec.has_signal() is False


# ===========================================================================
# 3. reopen_stream() tests
# ===========================================================================

class TestReopenStream:
    def test_closes_and_reopens(self):
        rec = _make_recorder()
        mock_stream = MagicMock()
        mock_stream.active = True
        mock_stream.closed = False
        mock_stream.stopped = False
        rec._stream = mock_stream
        rec._last_callback_time = time.monotonic()

        with patch("voiceio.recorder.sd") as mock_sd:
            new_stream = MagicMock()
            mock_sd.InputStream.return_value = new_stream
            rec.reopen_stream()

        # Old stream should have been stopped and closed
        mock_stream.stop.assert_called_once()
        mock_stream.close.assert_called_once()
        # New stream should be opened and started
        new_stream.start.assert_called_once()
        assert rec._stream is new_stream

    def test_resets_heartbeat(self):
        rec = _make_recorder()
        mock_stream = MagicMock()
        rec._stream = mock_stream
        rec._last_callback_time = time.monotonic() - 100.0

        with patch("voiceio.recorder.sd") as mock_sd:
            mock_sd.InputStream.return_value = MagicMock()
            rec.reopen_stream()

        assert rec._last_callback_time == 0.0


# ===========================================================================
# 4. tray is_alive() tests
# ===========================================================================

class TestTrayIsAlive:
    def test_indicator_alive(self):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = None  # still running

        with patch("voiceio.tray._proc", mock_proc), \
             patch("voiceio.tray._backend", "indicator"):
            from voiceio import tray
            assert tray.is_alive() is True

    def test_indicator_dead(self):
        mock_proc = MagicMock()
        mock_proc.poll.return_value = 1  # exited with code 1

        with patch("voiceio.tray._proc", mock_proc), \
             patch("voiceio.tray._backend", "indicator"):
            from voiceio import tray
            assert tray.is_alive() is False

    def test_indicator_proc_none(self):
        with patch("voiceio.tray._proc", None), \
             patch("voiceio.tray._backend", "indicator"):
            from voiceio import tray
            assert tray.is_alive() is False

    def test_pystray_alive(self):
        with patch("voiceio.tray._backend", "pystray"):
            from voiceio import tray
            assert tray.is_alive() is True

    def test_no_backend_has_nothing_to_restart(self):
        # restart() only revives the indicator subprocess: a tray that never
        # started (macOS, no backend) must not warn "died" every health check.
        with patch("voiceio.tray._backend", None):
            from voiceio import tray
            assert tray.is_alive() is True


# ===========================================================================
# 5. Health watchdog audio backoff tests
# ===========================================================================

class TestHealthWatchdogAudioBackoff:
    def test_stream_failure_triggers_reopen(self):
        vio, _, _ = _make_vio()
        vio.recorder.stream_health = MagicMock(return_value=(False, "stream not active"))
        vio.recorder.reopen_stream = MagicMock()
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray"):
            vio._watchdog.check()

        vio.recorder.reopen_stream.assert_called_once()

    def test_successful_recovery_resets_backoff(self):
        vio, _, _ = _make_vio()
        vio._watchdog._stream_fail_count = 3
        vio._watchdog._next_stream_retry = 0  # allow retry
        vio.recorder.stream_health = MagicMock(return_value=(False, "stream not active"))
        vio.recorder.reopen_stream = MagicMock()  # succeeds (no exception)
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray"):
            vio._watchdog.check()

        assert vio._watchdog._stream_fail_count == 0
        assert vio._watchdog._next_stream_retry == 0

    def test_failed_recovery_increments_backoff(self):
        vio, _, _ = _make_vio()
        vio._watchdog._stream_fail_count = 0
        vio._watchdog._next_stream_retry = 0
        vio.recorder.stream_health = MagicMock(return_value=(False, "stream not active"))
        vio.recorder.reopen_stream = MagicMock(side_effect=OSError("device gone"))
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray"):
            vio._watchdog.check()

        assert vio._watchdog._stream_fail_count == 1
        assert vio._watchdog._next_stream_retry > 0

    def test_backoff_skips_retry(self):
        """When in backoff, a health check should not attempt reopen."""
        vio, _, _ = _make_vio()
        vio._watchdog._stream_fail_count = 2
        vio._watchdog._next_stream_retry = time.monotonic() + 999  # far future
        vio.recorder.stream_health = MagicMock(return_value=(False, "stream not active"))
        vio.recorder.reopen_stream = MagicMock()
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray"):
            vio._watchdog.check()

        vio.recorder.reopen_stream.assert_not_called()

    def test_external_recovery_resets_backoff(self):
        """If stream becomes healthy on its own, backoff resets."""
        vio, _, _ = _make_vio()
        vio._watchdog._stream_fail_count = 3
        vio._watchdog._next_stream_retry = time.monotonic() + 100
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray"):
            vio._watchdog.check()

        assert vio._watchdog._stream_fail_count == 0
        assert vio._watchdog._next_stream_retry == 0

    def test_repeated_failures_increase_delay(self):
        """Each failure should increase the backoff delay."""
        vio, _, _ = _make_vio()
        vio.recorder.stream_health = MagicMock(return_value=(False, "stream not active"))
        vio.recorder.reopen_stream = MagicMock(side_effect=OSError("device gone"))
        vio.decoder.healthy = MagicMock(return_value=True)

        delays = []
        with patch("voiceio.watchdog.tray"):
            for _ in range(3):
                vio._watchdog._next_stream_retry = 0  # allow retry each time
                before = time.monotonic()
                vio._watchdog.check()
                delays.append(vio._watchdog._next_stream_retry - before)

        # Each delay should be larger (10, 20, 40)
        assert delays[0] < delays[1] < delays[2]

    def test_zero_callback_reopen_loop_backs_off_and_sets_tray_error(self):
        """If a reopened stream never fires a callback ('since open'), watchdog
        must back off exponentially and show tray error instead of hammering
        PortAudio every 10s forever."""
        vio, _, _ = _make_vio()
        vio.recorder.stream_health = MagicMock(
            return_value=(False, "no audio callback since open (10.0s)")
        )
        vio.recorder.reopen_stream = MagicMock()  # opens without raising, still silent
        vio.decoder.healthy = MagicMock(return_value=True)

        delays = []
        with patch("voiceio.watchdog.tray") as mock_tray:
            for _ in range(3):
                vio._watchdog._next_stream_retry = 0
                before = time.monotonic()
                vio._watchdog.check()
                delays.append(vio._watchdog._next_stream_retry - before)

        assert vio._watchdog._stream_fail_count == 3
        assert delays[0] < delays[1] < delays[2]
        mock_tray.set_error.assert_called_with(True)

    def test_backoff_waits_for_first_callback_before_resetting(self):
        """During a freshly reopened stream's 5s grace window (_opened_at > 0,
        _last_callback_time == 0), healthy stream_health() must not clear backoff
        until a real callback actually arrives."""
        vio, _, _ = _make_vio()
        vio._watchdog._stream_fail_count = 2
        vio._watchdog._next_stream_retry = time.monotonic() + 20
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.recorder._opened_at = time.monotonic()
        vio.recorder._last_callback_time = 0.0
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray") as mock_tray:
            vio._watchdog.check()
            assert vio._watchdog._stream_fail_count == 2  # still waiting for audio

            vio.recorder._last_callback_time = time.monotonic()
            vio._watchdog.check()
            assert vio._watchdog._stream_fail_count == 0
            assert vio._watchdog._next_stream_retry == 0
            mock_tray.set_error.assert_called_with(False)


# ===========================================================================
# 6. Pre-flight stream check in _do_start()
# ===========================================================================

class TestPreFlightStreamCheck:
    def test_unhealthy_stream_gets_reopened(self):
        vio, _, _ = _make_vio()
        vio.recorder.stream_health = MagicMock(return_value=(False, "stream not active"))
        vio.recorder.reopen_stream = MagicMock()
        vio.recorder.has_signal = MagicMock(return_value=True)

        vio.on_hotkey()

        vio.recorder.reopen_stream.assert_called_once()
        assert vio.recorder.is_recording

    def test_recording_aborts_if_reopen_fails(self):
        from voiceio.app import _State

        vio, _, _ = _make_vio()
        vio.recorder.stream_health = MagicMock(return_value=(False, "stream not active"))
        vio.recorder.reopen_stream = MagicMock(side_effect=OSError("no device"))

        vio.on_hotkey()

        # Recording should NOT have started
        assert not vio.recorder.is_recording
        assert vio._state == _State.IDLE

    def test_healthy_stream_no_reopen(self):
        vio, _, _ = _make_vio()
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.recorder.reopen_stream = MagicMock()
        vio.recorder.has_signal = MagicMock(return_value=True)

        vio.on_hotkey()

        vio.recorder.reopen_stream.assert_not_called()
        assert vio.recorder.is_recording


# ===========================================================================
# 7. Streaming worker exception handling
# ===========================================================================

class TestStreamingWorkerExceptionHandling:
    def test_worker_catches_exception_and_continues(self):
        """Worker loop should catch exceptions in _transcribe_and_apply and keep running."""
        mock_decoder = FakeDecoder()
        mock_typer = MagicMock()
        mock_typer.name = "clipboard"
        mock_recorder = MagicMock()
        mock_recorder.sample_rate = 16000
        mock_recorder.get_audio_so_far.return_value = np.zeros(32000, dtype=np.float32)

        from voiceio.streaming import StreamingSession

        session = StreamingSession(
            mock_decoder, mock_typer, mock_recorder,
            generation=0,
        )

        call_count = 0

        def flaky_transcribe(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                raise RuntimeError("transient error")
            # On 3rd call, stop the session to let the test finish
            session._stop_event.set()

        session._transcribe_and_apply = flaky_transcribe

        # Start the worker (runs in its own thread)
        session._stop_event = threading.Event()
        session._pending = threading.Event()
        orig_wait = session._pending.wait
        session._pending.wait = lambda timeout=None: orig_wait(
            timeout=min(timeout, 0.02) if timeout is not None else None
        )
        session._pending.set()  # trigger immediate processing

        worker = threading.Thread(target=session._worker_loop, daemon=True)
        worker.start()

        # Wait for the worker to process through the exceptions
        worker.join(timeout=5)
        assert not worker.is_alive(), "Worker thread should have exited"
        # Worker called our function multiple times without dying
        assert call_count >= 2, f"Expected at least 2 calls, got {call_count}"

    def test_final_transcription_exception_does_not_crash(self):
        """Exception during final transcription should be caught."""
        mock_decoder = FakeDecoder()
        mock_decoder.transcribe.side_effect = RuntimeError("model crash")
        mock_typer = MagicMock()
        mock_typer.name = "clipboard"
        mock_recorder = MagicMock()
        mock_recorder.sample_rate = 16000
        mock_recorder.get_audio_so_far.return_value = np.zeros(32000, dtype=np.float32)

        from voiceio.streaming import StreamingSession

        session = StreamingSession(
            mock_decoder, mock_typer, mock_recorder,
            generation=0,
        )

        # Set up for immediate stop (skip the main loop, just do final pass)
        session._stop_event.set()
        session._pending.set()
        session._final_audio = np.zeros(32000, dtype=np.float32)

        # Should not raise — exceptions caught inside _worker_loop
        worker = threading.Thread(target=session._worker_loop, daemon=True)
        worker.start()
        worker.join(timeout=5)
        assert not worker.is_alive(), "Worker thread should have exited"


# ===========================================================================
# 8. Tray watchdog in Watchdog.check()
# ===========================================================================

class TestTrayWatchdog:
    def test_tray_restart_when_dead(self):
        vio, _, _ = _make_vio()
        vio.cfg.tray.enabled = True
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray") as mock_tray:
            mock_tray.is_alive.return_value = False
            vio._watchdog.check()
            mock_tray.restart.assert_called_once_with(vio.on_tray_click)

    def test_tray_not_restarted_when_alive(self):
        vio, _, _ = _make_vio()
        vio.cfg.tray.enabled = True
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray") as mock_tray:
            mock_tray.is_alive.return_value = True
            vio._watchdog.check()
            mock_tray.restart.assert_not_called()

    def test_tray_not_checked_when_disabled(self):
        vio, _, _ = _make_vio()
        vio.cfg.tray.enabled = False
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.decoder.healthy = MagicMock(return_value=True)

        with patch("voiceio.watchdog.tray") as mock_tray:
            vio._watchdog.check()
            mock_tray.is_alive.assert_not_called()


# ===========================================================================
# 9. Boot-race and typer re-probe (regression tests for 0.3.6 fix)
# ===========================================================================

_linux_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="Boot-race scenario is Linux-specific "
           "(macOS/Windows detect display server from sys.platform)",
)


class TestBootRaceAndReProbe:
    """Tests for the fix where platform.detect's lru_cache froze a stale
    display=unknown result at boot, defeating all re-probe logic."""

    @_linux_only
    def test_redetect_clears_lru_cache(self):
        """platform.redetect must call cache_clear so env changes take effect."""
        from voiceio import platform as plat

        # Warm the cache with display=unknown (simulating boot before env ready)
        with patch.dict("os.environ", {}, clear=True):
            plat.detect.cache_clear()
            p1 = plat.detect()
            assert p1.display_server == "unknown"

        # Env vars appear. Plain detect() would return cached unknown;
        # redetect() must clear cache and return the fresh values.
        with patch.dict("os.environ", {
            "XDG_SESSION_TYPE": "wayland",
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_CURRENT_DESKTOP": "GNOME",
        }):
            p2 = plat.redetect()
            assert p2.display_server == "wayland"
            assert p2.desktop == "gnome"

        plat.detect.cache_clear()

    def test_import_graphical_env_is_one_shot(self):
        """After all vars are present, import_graphical_env becomes a no-op
        (no subprocess every health-check cycle)."""
        from voiceio import platform as plat_mod
        from voiceio.platform import import_graphical_env

        plat_mod._graphical_env_complete = False

        with patch.dict("os.environ", {
            "DISPLAY": ":0",
            "XAUTHORITY": "/run/user/1000/.mutter-Xwaylandauth.TEST",
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "wayland",
            "XDG_CURRENT_DESKTOP": "GNOME",
            "XDG_SESSION_DESKTOP": "gnome",
        }):
            with patch("subprocess.check_output") as mock_sub:
                import_graphical_env()
                assert plat_mod._graphical_env_complete is True
                mock_sub.assert_not_called()  # all vars present → no subprocess
                import_graphical_env()
                mock_sub.assert_not_called()  # still no subprocess

        plat_mod._graphical_env_complete = False

    def test_import_graphical_env_pulls_xauthority(self):
        """Without the X auth cookie, xclip fails silently inside the daemon
        and clipboard copies fall back to focus-stealing wl-copy — whose
        focus-out discards any visible IBus preedit (the flashing preview)."""
        import os

        from voiceio import platform as plat_mod
        from voiceio.platform import import_graphical_env

        plat_mod._graphical_env_complete = False
        env = {
            "DISPLAY": ":0",
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "wayland",
            "XDG_CURRENT_DESKTOP": "GNOME",
            "XDG_SESSION_DESKTOP": "gnome",
        }
        with patch.dict("os.environ", env, clear=True):
            with patch(
                "subprocess.check_output",
                return_value="XAUTHORITY=/run/user/1000/.mutter-Xwaylandauth.TEST\n",
            ):
                import_graphical_env()
            assert os.environ["XAUTHORITY"] == "/run/user/1000/.mutter-Xwaylandauth.TEST"
            assert plat_mod._graphical_env_complete is True

        plat_mod._graphical_env_complete = False

    def test_try_upgrade_typer_upgrades_from_clipboard_to_ibus(self):
        """When chain has ibus first and current is clipboard, upgrade."""
        vio, _, _ = _make_vio()
        vio._typers.platform = MagicMock(display_server="wayland", desktop="gnome")
        vio._typers.typer = MagicMock()
        vio._typers.typer.name = "clipboard"

        # Make the ClipboardTyper isinstance check false (we're using MagicMock)
        better = MagicMock()
        better.name = "ibus"

        with patch("voiceio.typers.manager.typer_chain.resolve", return_value=[
            ("ibus", better, MagicMock(ok=True)),
            ("clipboard", vio._typers.typer, MagicMock(ok=True)),
        ]), patch("voiceio.typers.manager.typer_chain.select", return_value=better), \
             patch("voiceio.typers.manager.typer_chain._get_chain",
                   return_value=["ibus", "clipboard"]), \
             patch.object(vio._ibus, "up", side_effect=[False, True]), \
             patch.object(vio._ibus, "ensure_engine") as mock_ensure:
            result = vio._typers.try_upgrade(reason="test")
            assert result is True
            assert vio._typers.typer is better
            mock_ensure.assert_called_once()

    def test_try_upgrade_typer_no_upgrade_when_already_best(self):
        """If already on the first entry in the chain, no upgrade."""
        vio, _, _ = _make_vio()
        vio._typers.platform = MagicMock(display_server="wayland", desktop="gnome")
        vio._typers.typer = MagicMock()
        vio._typers.typer.name = "ibus"

        with patch("voiceio.typers.manager.typer_chain._get_chain",
                   return_value=["ibus", "clipboard"]):
            result = vio._typers.try_upgrade(reason="test")
            assert result is False

    def test_try_upgrade_typer_no_upgrade_when_unknown_platform(self):
        """Regression: with display=unknown the chain is ['clipboard'], and
        upgrade should early-return False (this was silent and defeated the
        health loop before the lru_cache fix)."""
        vio, _, _ = _make_vio()
        vio._typers.platform = MagicMock(display_server="unknown", desktop="unknown")
        vio._typers.typer = MagicMock()
        vio._typers.typer.name = "clipboard"

        with patch("voiceio.typers.manager.typer_chain._get_chain",
                   return_value=["clipboard"]):
            result = vio._typers.try_upgrade(reason="test")
            assert result is False

    def test_boot_race_healed_by_health_check(self):
        """Simulate: __init__ ran with display=unknown and picked clipboard.
        Later, env vars become available and health check should upgrade."""
        from voiceio import platform as plat

        vio, _, _ = _make_vio()
        # Simulate the stale state as if we started at boot
        vio._typers.platform = MagicMock(display_server="unknown", desktop="unknown")
        vio._typers.typer = MagicMock()
        vio._typers.typer.name = "clipboard"
        vio.recorder.stream_health = MagicMock(return_value=(True, ""))
        vio.decoder.healthy = MagicMock(return_value=True)
        vio.cfg.tray.enabled = False

        # Env arrives; health check should re-import, re-detect, and upgrade.
        better = MagicMock()
        better.name = "ibus"
        better.probe.return_value = MagicMock(ok=True)

        # Force env import to go through; reset one-shot flag
        plat._graphical_env_complete = False

        fresh_platform = MagicMock(display_server="wayland", desktop="gnome")

        with patch.dict("os.environ", {
            "DISPLAY": ":0",
            "WAYLAND_DISPLAY": "wayland-0",
            "XDG_SESSION_TYPE": "wayland",
            "XDG_CURRENT_DESKTOP": "GNOME",
            "XDG_SESSION_DESKTOP": "gnome",
        }), patch("voiceio.platform.redetect", return_value=fresh_platform), \
             patch("voiceio.typers.manager.typer_chain._get_chain",
                   return_value=["ibus", "clipboard"]), \
             patch("voiceio.typers.manager.typer_chain.resolve", return_value=[
                 ("ibus", better, MagicMock(ok=True)),
             ]), patch("voiceio.typers.manager.typer_chain.select", return_value=better), \
             patch.object(vio._ibus, "up", return_value=True):
            vio._watchdog.check()

        assert vio._typers.typer is better
        assert vio.platform is fresh_platform
        plat.detect.cache_clear()
        plat._graphical_env_complete = False

    def test_on_typer_broken_defers_until_idle(self):
        """Mid-recording, a broken typer must NOT be hot-swapped."""
        from voiceio.app import _State

        vio, _, _ = _make_vio()
        vio._state = _State.RECORDING
        original_typer = vio._typers.typer

        # Call the handler directly (no thread) to check it respects state.
        # The real handler kicks off a thread; we test the internal method.
        with patch.object(vio._typers, "try_upgrade") as mock_upgrade:
            # Simulate the thread having already waited: state is still RECORDING
            # Force deadline-past by calling with state still RECORDING
            # We invoke _deferred_upgrade with a very short timeout
            # by mocking time.monotonic and time.sleep.
            with patch("voiceio.typers.manager.time.monotonic",
                       side_effect=[0, 100, 100, 100]), \
                 patch("voiceio.typers.manager.time.sleep"):
                vio._typers._deferred_upgrade()
            mock_upgrade.assert_not_called()
        assert vio._typers.typer is original_typer

    def test_on_typer_broken_runs_when_idle(self):
        """Once IDLE is reached, the deferred upgrade runs."""
        from voiceio.app import _State

        vio, _, _ = _make_vio()
        vio._state = _State.IDLE

        with patch.object(vio._typers, "try_upgrade") as mock_upgrade, \
             patch("voiceio.platform.import_graphical_env"), \
             patch("voiceio.platform.redetect",
                   return_value=vio.platform), \
             patch("voiceio.typers.manager.time.sleep"):
            vio._typers._deferred_upgrade()
            mock_upgrade.assert_called_once_with(reason="streaming-failure")


class TestZombieStreamRecovery:
    """A 'healthy' stream delivering all zeros (post-suspend zombie) must be
    reopened at recording start, not just logged (2026-07-06 field failure)."""

    def test_zombie_stream_triggers_reopen(self):
        from unittest.mock import MagicMock, patch
        from voiceio import app as app_mod

        app = MagicMock()
        app._shut_out.return_value = False
        app._idle_audio.ensure_open.return_value = False   # stream was warm
        app.recorder.stream_health.return_value = (True, "")
        app.recorder.is_zombie.return_value = True
        app.recorder.has_signal.return_value = True  # healthy after reopen
        app._streaming = False
        app.cfg.data.capture_context = False
        app._start_cue_secs.return_value = 0.0
        app._last_hotkey = 0.0
        app._start_recording = lambda rid, cue_at: app_mod.VoiceIO._start_recording(
            app, rid, cue_at)
        with patch.object(app_mod.time, "sleep"):
            app_mod.VoiceIO._do_start(app)
        app.recorder.reopen_stream.assert_called_once()
        app.recorder.start.assert_called_once()

    def test_zombie_reopen_failure_aborts_recording(self):
        from unittest.mock import MagicMock, patch
        from voiceio import app as app_mod

        app = MagicMock()
        app._shut_out.return_value = False
        app._idle_audio.ensure_open.return_value = False   # stream was warm
        app.recorder.stream_health.return_value = (True, "")
        app.recorder.is_zombie.return_value = True
        app.recorder.reopen_stream.side_effect = OSError("no device")
        with patch.object(app_mod.time, "sleep"):
            app_mod.VoiceIO._do_start(app)
        app.recorder.start.assert_not_called()

    def test_empty_ring_is_not_zombie(self):
        """A fresh/headless stream (ring not yet full) must not trigger the
        reopen path — that broke CI machines with no audio device."""
        from voiceio.config import AudioConfig
        from voiceio.recorder import AudioRecorder

        rec = AudioRecorder(AudioConfig())
        assert rec.is_zombie() is False

    def test_full_ring_of_zeros_is_zombie(self):
        import numpy as np
        from voiceio.config import AudioConfig
        from voiceio.recorder import AudioRecorder

        rec = AudioRecorder(AudioConfig())
        rec._ring.append(np.zeros(rec._ring._max, dtype=np.float32))
        assert rec.is_zombie() is True
        # any real signal → not a zombie
        rec._ring.append(np.full(rec._ring._max, 0.1, dtype=np.float32))
        assert rec.is_zombie() is False


def test_app_imports_when_portaudio_cannot_initialize(tmp_path):
    # ubuntu-26.04 runners: libportaudio2 pulls libpulse0, and with no pulse
    # server `import sounddevice` raises; importing voiceio.app must not.
    import subprocess
    import sys
    (tmp_path / "sounddevice.py").write_text(
        "class PortAudioError(Exception): pass\n"
        "raise PortAudioError('PulseAudio_Initialize: Can\\'t connect to server')\n")
    code = ("import voiceio.app, voiceio.recorder as r\n"
            "try:\n    r.sd.InputStream\nexcept Exception as e:\n"
            "    print(type(e).__name__)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(tmp_path)})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "PortAudioError"
