"""Tests for the daemon state machine and daemon/streaming/IBus concurrency invariants."""
from __future__ import annotations

import random
import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fakes import FakeDecoder

from voiceio.app import _Take
from voiceio.outputs import Output
from voiceio.config import AudioConfig, Config
from voiceio.ibus.session import IBusSession
from voiceio.platform import Platform
from voiceio.recorder import AudioRecorder
from voiceio.recovery import Recovery
from voiceio.state import (
    ALLOWED_TRANSITIONS,
    DaemonEvent,
    DaemonState,
    DaemonStateMachine,
    InvalidTransition,
    OutputDisposition,
    ToggleAction,
    next_state,
)
from voiceio.streaming import StreamingSession
from voiceio.typers.base import StreamingTyper, TyperBackend
from voiceio.typers.manager import TyperManager


# ── Pure state machine & finite transition table ────────────────────────


class TestTransitionTable:
    def test_all_allowed_transitions_return_valid_state(self):
        for (src, ev), dst in ALLOWED_TRANSITIONS.items():
            assert isinstance(src, DaemonState)
            assert isinstance(ev, DaemonEvent)
            assert isinstance(dst, DaemonState)
            assert next_state(src, ev) is dst

    def test_disallowed_transitions_raise(self):
        for state in DaemonState:
            for event in DaemonEvent:
                if (state, event) not in ALLOWED_TRANSITIONS:
                    with pytest.raises(InvalidTransition):
                        next_state(state, event)

    def test_decide_toggle_is_total_over_all_states(self):
        sm = DaemonStateMachine()
        for state in DaemonState:
            sm.state = state
            for pending in (False, True):
                action = sm.decide_toggle(has_pending_stop=pending)
                assert isinstance(action, ToggleAction)
        sm.state = DaemonState.IDLE
        assert sm.decide_toggle(has_pending_stop=False) is ToggleAction.START
        assert sm.decide_toggle(has_pending_stop=True) is ToggleAction.START
        sm.state = DaemonState.FINALIZING
        assert sm.decide_toggle(has_pending_stop=False) is ToggleAction.START
        assert sm.decide_toggle(has_pending_stop=True) is ToggleAction.START
        sm.state = DaemonState.RECORDING
        assert sm.decide_toggle(has_pending_stop=False) is ToggleAction.STOP
        assert sm.decide_toggle(has_pending_stop=True) is ToggleAction.RESUME
        sm.state = DaemonState.ERROR
        assert sm.decide_toggle(has_pending_stop=False) is ToggleAction.RECOVER_AND_START
        assert sm.decide_toggle(has_pending_stop=True) is ToggleAction.RECOVER_AND_START

    def test_decide_release_modes_and_boundaries(self):
        sm = DaemonStateMachine()
        rid = sm.begin_recording()
        assert sm.decide_release(held=None, released_at=10.0, mode="hold", hold_ms=500) is False
        assert sm.decide_release(held=(10.0, rid), released_at=11.0, mode="toggle", hold_ms=500) is False
        assert sm.decide_release(held=(10.0, rid + 1), released_at=11.0, mode="hold", hold_ms=500) is False
        assert sm.decide_release(held=(10.0, rid), released_at=10.1, mode="hold", hold_ms=500) is True
        assert sm.decide_release(held=(10.0, rid), released_at=10.49, mode="auto", hold_ms=500) is False
        assert sm.decide_release(held=(10.0, rid), released_at=10.50, mode="auto", hold_ms=500) is True
        sm.stop_recording(streaming=True)
        assert sm.decide_release(held=(10.0, rid), released_at=11.0, mode="hold", hold_ms=500) is False

    def test_chaos_interleavings_preserve_invariants(self):
        """Seeded randomized interleaving across starts, stops, cancels,
        overlapping finalizers, decoder failures, and recoveries."""
        rng = random.Random(20261128)
        for _ in range(50):
            sm = DaemonStateMachine()
            in_flight_gens: list[int] = []
            cancelled_gens: set[int] = set()
            prev_gen = 0
            prev_rid = 0

            for _step in range(80):
                op = rng.choice([
                    "start", "stop_streaming", "stop_batch",
                    "finalize_done", "cancel", "decoder_failed", "recover", "claim",
                ])
                if op == "start" and sm.state in (DaemonState.IDLE, DaemonState.FINALIZING):
                    rid = sm.begin_recording()
                    assert rid == prev_rid + 1
                    prev_rid = rid
                elif op == "stop_streaming" and sm.state is DaemonState.RECORDING:
                    gen, _rid, _ = sm.stop_recording(streaming=True)
                    assert gen > prev_gen
                    prev_gen = gen
                    in_flight_gens.append(gen)
                elif op == "stop_batch" and sm.state is DaemonState.RECORDING:
                    gen, _rid, _ = sm.stop_recording(streaming=False)
                    sm.begin_batch(gen)
                    assert gen > prev_gen
                    prev_gen = gen
                    in_flight_gens.append(gen)
                elif op == "finalize_done" and in_flight_gens:
                    gen = in_flight_gens.pop(rng.randrange(len(in_flight_gens)))
                    disp = sm.classify_final_output(gen)
                    if gen in cancelled_gens:
                        assert disp is OutputDisposition.CANCELLED
                        cancelled_gens.discard(gen)
                    else:
                        assert disp is (OutputDisposition.SUPERSEDED if gen <= sm.overtaken
                                        else OutputDisposition.CURRENT)
                    sm.finish_finalizing(gen)
                    sm.end_batch(gen)
                elif op == "cancel":
                    if sm.state is DaemonState.RECORDING:
                        sm.cancel_recording()
                    elif sm.state is DaemonState.FINALIZING or sm.has_cancellable_batch:
                        cgen = sm.cancel_output()
                        cancelled_gens.add(cgen)
                elif op == "decoder_failed":
                    entered = sm.on_decoder_failed()
                    assert entered == (sm.state is DaemonState.ERROR)
                elif op == "claim" and in_flight_gens:
                    gen, before = rng.choice(in_flight_gens), sm.overtaken
                    if not sm.claim(gen):       # it overtakes nobody then
                        assert gen in sm.cancelled or gen <= before == sm.overtaken
                        continue
                    assert sm.may_type(gen) and gen not in sm.cancelled
                    assert not any(sm.may_type(g) for g in in_flight_gens if g < gen)
                elif op == "recover" and sm.state is DaemonState.ERROR:
                    sm.on_recovered()

                assert sm.generation >= prev_gen
                assert sm.recording_id >= prev_rid

            # Drain all remaining in-flight finalizers: no leaked cancelled gens,
            # and if not actively recording or in ERROR, daemon settles to IDLE.
            for gen in in_flight_gens:
                disp = sm.classify_final_output(gen)
                if gen in cancelled_gens:
                    assert disp is OutputDisposition.CANCELLED
                    cancelled_gens.discard(gen)
                sm.finish_finalizing(gen)
                sm.end_batch(gen)
            if sm.state is DaemonState.FINALIZING:
                # Every in-flight streaming generation drained -> cannot be stuck!
                assert False, "Daemon stuck in FINALIZING after all finalizers drained"
            assert not cancelled_gens
            assert not sm.cancelled
            assert not sm.batch_generations


# ── Concurrency & lifecycle regressions ─────────────────────────────────


def _make_vio(streaming: bool = True):
    cfg = Config()
    cfg.output.streaming = streaming
    cfg.output.copy_to_clipboard = "off"
    hotkey = MagicMock()
    hotkey.name = "socket"
    typer = MagicMock(spec=TyperBackend)
    typer.name = "clipboard"
    with patch("voiceio.app.hotkey_chain.select", return_value=hotkey), \
         patch("voiceio.app.typer_chain.select", return_value=typer), \
         patch("voiceio.app.build_decoder", return_value=FakeDecoder()), \
         patch("voiceio.app.plat.detect") as detect:
        detect.return_value = MagicMock(display_server="wayland", desktop="gnome", is_gnome=True)
        from voiceio.app import VoiceIO
        vio = VoiceIO(cfg)
    vio.recorder = vio._mic.recorder = MagicMock(sample_rate=16000)
    vio.recorder.get_meter.return_value = {"clip_ratio": 0.0, "peak": 0.0}
    vio._quiet = MagicMock()
    vio._typers = MagicMock()
    vio._typers.pastes_from_clipboard = False
    vio._spool = MagicMock()
    vio._spool.over_cap.return_value = []
    vio.engine = MagicMock()
    vio._recovery = Recovery(vio._spool, vio.engine, vio._untyped, cfg, 16000)
    vio._play_feedback = MagicMock()
    return vio


class TestFinalizeExceptionSafety:
    def test_finalize_exception_releases_ibus_and_exits_finalizing(self):
        """An exception inside _finish must never strand the daemon
        in FINALIZING or leak the IBus claim / spool file."""
        vio = _make_vio(streaming=True)
        session = MagicMock()
        session.interim_text = ""
        session.stop.side_effect = RuntimeError("unexpected boom")
        vio._state = DaemonState.RECORDING
        vio._recording = 5
        vio._session = session
        vio.recorder.stop.return_value = np.zeros(16000, dtype=np.float32)

        with patch("voiceio.app.tray") as mock_tray, \
             patch.object(vio._outputs, "run", side_effect=lambda fn, *a: fn(*a)):
            vio._do_stop()

        assert vio._state is DaemonState.IDLE
        assert vio._finalizing is None
        vio._typers.end.assert_called_once_with(5)
        vio._spool.finish.assert_called_once_with(5)
        mock_tray.set_processing.assert_called_with(False)

    def test_cancel_during_paste_last_does_not_leak_cancelled_or_bump_gen(self):
        """Non-streaming cancel must ignore paste_last() outputs."""
        vio = _make_vio(streaming=False)
        vio._state = DaemonState.IDLE
        vio._outputs._running = 1  # e.g. paste_last() running, NOT a batch decode
        gen_before = vio._generation
        vio.cancel()
        assert vio._generation == gen_before
        assert not vio._cancelled

    def test_context_title_snapshot_survives_overlapping_recording(self):
        """Starting recording B while recording A finalizes must not clobber A's
        captured context title."""
        vio = _make_vio(streaming=True)
        vio.cfg.data.capture_context = True
        vio.cfg.data.retain_audio = False
        vio._state = DaemonState.RECORDING
        vio._recording = 1
        vio._takes[1] = _Take(title="Editor — notes.md")
        session = MagicMock()
        session.interim_text = ""
        session.raw_final_text = "hello"
        session.final_segments = []
        session.final_latency = {}
        session.trace = []

        def fake_stop(audio, speech=None):
            vio._takes[2] = _Take(title="Browser — other tab")      # B starts
            return "hello"

        session.stop.side_effect = fake_stop
        vio._session = session
        vio.recorder.stop.return_value = np.zeros(16000, dtype=np.float32)

        with patch.object(vio._outputs, "run", side_effect=lambda fn, *a: fn(*a)):
            vio._do_stop()

        commit_extra = vio.engine.commit.call_args.kwargs["extra"]
        assert commit_extra["context"] == "Editor — notes.md"

    def test_late_capture_context_does_not_overwrite_newer_recording_title(self):
        vio = _make_vio(streaming=True)
        vio.cfg.model.screen_vocabulary = False
        vio.cfg.data.capture_context = True
        vio._state = DaemonState.RECORDING
        vio._recording = 2
        vio._takes.update({1: _Take(title="Old Window"), 2: _Take(title="New Window")})

        with patch("voiceio.retention.active_window_title", return_value="Stale Window"):
            vio._capture_context(rid=1)

        assert [vio._takes[rid].title for rid in (1, 2)] == ["Old Window", "New Window"]


class TestStreamingConcurrencyFixes:
    def test_stopping_old_session_never_clobbers_new_sessions_vad_pause_hook(self):
        """Regression: Recording B installs its _on_vad_pause on the shared
        AudioRecorder while Recording A's stop() is still finalizing. When A's
        stop() finishes, it must NOT erase B's callback."""
        rec = AudioRecorder(AudioConfig(sample_rate=16000))
        dec_a = FakeDecoder()
        dec_b = FakeDecoder()
        in_decode = threading.Event()
        release = threading.Event()

        def slow_decode(audio, **kw):
            in_decode.set()
            release.wait(5)
            return "first"

        dec_a.transcribe.side_effect = slow_decode
        typer = MagicMock(spec=StreamingTyper)

        sess_a = StreamingSession(dec_a, typer, rec)
        sess_b = StreamingSession(dec_b, typer, rec)

        rec.set_on_speech_pause(sess_a._on_vad_pause)
        audio = np.zeros(16000, dtype=np.float32)
        t = threading.Thread(target=sess_a.stop, args=(audio,))
        t.start()
        assert in_decode.wait(2)

        # Recording B starts while A is still in final decode
        rec.set_on_speech_pause(sess_b._on_vad_pause)
        release.set()
        t.join(2)
        assert not t.is_alive()
        assert rec._on_speech_pause == sess_b._on_vad_pause

    def test_stop_after_cancel_skips_final_decode(self):
        decoder = FakeDecoder()
        typer = MagicMock(spec=StreamingTyper)
        rec = MagicMock(sample_rate=16000)
        session = StreamingSession(decoder, typer, rec)
        assert session.cancel() is True
        result = session.stop(np.zeros(32000, dtype=np.float32))
        assert result == ""
        decoder.transcribe.assert_not_called()

    def test_set_typer_ignored_after_cancel_or_final_shown(self):
        decoder = FakeDecoder()
        decoder.transcribe.return_value = "done"
        typer1 = MagicMock(spec=StreamingTyper)
        typer2 = MagicMock(spec=TyperBackend)
        rec = MagicMock(sample_rate=16000)

        s1 = StreamingSession(decoder, typer1, rec)
        s1.cancel()
        s1.set_typer(typer2)
        assert s1._display.typer is typer1

        s2 = StreamingSession(decoder, typer1, rec)
        s2.stop(np.zeros(32000, dtype=np.float32))
        s2.set_typer(typer2)
        assert s2._display.typer is typer1


class TestWatchdogBackoffDoesNotStarveOtherChecks:
    def test_audio_backoff_still_runs_tray_bubble_idle_typer_and_ibus_checks(self):
        vio = _make_vio(streaming=True)
        vio.cfg.tray.enabled = True
        vio._watchdog._stream_fail_count = 2
        vio._watchdog._next_stream_retry = time.monotonic() + 300
        vio._watchdog._recorder = vio.recorder
        vio._watchdog._typers = vio._typers
        vio.recorder.stream_health = MagicMock(return_value=(False, "unplugged"))
        vio.recorder.reopen_stream = MagicMock()
        vio.decoder.healthy = MagicMock(return_value=True)
        vio._idle_audio = MagicMock()
        vio._watchdog._idle_audio = vio._idle_audio
        vio._typers.typer.name = "ibus"
        vio._ibus.health_tick = MagicMock()
        vio._ibus.hijacked = MagicMock(return_value=False)

        with patch("voiceio.watchdog.tray") as mock_tray, \
             patch("voiceio.watchdog.bubble") as mock_bubble:
            mock_tray.is_alive.return_value = False
            mock_bubble.is_alive.return_value = False
            vio._watchdog.check()

        vio.recorder.reopen_stream.assert_not_called()
        vio._idle_audio.tick.assert_called_once()
        mock_tray.restart.assert_called_once_with(vio.on_tray_click)
        mock_bubble.restart.assert_called_once_with()
        vio._typers.health_upkeep.assert_called_once()
        vio._ibus.health_tick.assert_called_once_with(True)


class TestIBusAndTyperManagerFixes:
    def test_ibus_hijacked_ignores_stale_probe_after_new_claim(self):
        """If recording 2 claims while switched_away() was probing for recording 1,
        hijacked() must not falsely mark recording 2 as hijacked."""
        sources = MagicMock()
        gen = [1]
        sess = IBusSession(
            lambda: MagicMock(is_gnome=True),
            is_idle=lambda: False,
            generation=lambda: gen[0],
            sources=sources,
        )
        sess._proc = MagicMock()
        sess._wanted = 1
        sess._claimer = sources

        def slow_switched_away():
            # Recording 2 claims mid-probe
            gen[0] = 2
            sess._wanted = 2
            return True

        sources.switched_away.side_effect = slow_switched_away
        assert sess.hijacked() is False
        assert sess._hijack_reported is False

    def test_ibus_shutdown_closes_stderr_file(self, tmp_path):
        sources = MagicMock()
        sess = IBusSession(
            lambda: MagicMock(is_gnome=True),
            is_idle=lambda: True,
            generation=lambda: 0,
            sources=sources,
        )
        f = open(tmp_path / "err.log", "w")
        sess._stderr_file = f
        with patch("voiceio.ibus.session.query_global_engine", return_value="xkb:us::eng"):
            sess.shutdown()
        assert f.closed
        assert sess._stderr_file is None

    def test_typer_manager_on_broken_is_single_flight(self):
        typer = MagicMock(spec=TyperBackend)
        typer.name = "clipboard"
        started = threading.Event()
        release = threading.Event()
        runs = []

        mgr = TyperManager(
            Platform(os="linux", display_server="wayland", desktop="gnome"),
            typer,
            ibus=MagicMock(),
            method="auto",
            auto_fallback=True,
            lock=threading.Lock(),
            is_idle=lambda: (started.set(), release.wait(2), True)[2],
            state=lambda: DaemonState.RECORDING,
            shutdown=threading.Event(),
        )
        mgr.swap_platform = MagicMock(return_value=False)

        orig = mgr._deferred_upgrade

        def tracked():
            runs.append(1)
            orig()

        mgr._deferred_upgrade = tracked
        mgr.on_broken()
        assert started.wait(2)
        mgr.on_broken()
        mgr.on_broken()
        release.set()
        for _ in range(100):
            if not mgr._upgrading:
                break
            time.sleep(0.01)
        assert len(runs) == 1

    def test_type_with_fallback_does_not_swap_typer_while_recording(self):
        old_typer = MagicMock(spec=TyperBackend)
        old_typer.name = "ydotool"
        old_typer.type_text.side_effect = RuntimeError("broken")
        old_typer.probe.return_value = MagicMock(ok=False, reason="dead")
        fallback_typer = MagicMock(spec=TyperBackend)
        fallback_typer.name = "clipboard"

        mgr = TyperManager(
            Platform(os="linux", display_server="wayland", desktop="gnome"),
            old_typer,
            ibus=MagicMock(),
            method="auto",
            auto_fallback=True,
            lock=threading.Lock(),
            is_idle=lambda: False,
            state=lambda: DaemonState.RECORDING,
            shutdown=threading.Event(),
        )
        with patch("voiceio.typers.manager.typer_chain.select", return_value=fallback_typer):
            mgr.type_with_fallback("hello")

        fallback_typer.type_text.assert_called_once_with("hello")
        assert mgr.typer is old_typer  # not hot-swapped while recording

    @pytest.mark.parametrize("state,should_swap", [
        (DaemonState.IDLE, True),
        ("IDLE", True),
        ("idle", True),
        (DaemonState.RECORDING, False),
        ("RECORDING", False),
        (DaemonState.FINALIZING, False),
        ("FINALIZING", False),
        (DaemonState.ERROR, False),
    ])
    def test_type_with_fallback_only_swaps_when_idle(self, state, should_swap):
        old_typer = MagicMock(spec=TyperBackend)
        old_typer.name = "ydotool"
        old_typer.type_text.side_effect = RuntimeError("broken")
        old_typer.probe.return_value = MagicMock(ok=False, reason="dead")
        fallback_typer = MagicMock(spec=TyperBackend)
        fallback_typer.name = "clipboard"

        mgr = TyperManager(
            Platform(os="linux", display_server="wayland", desktop="gnome"),
            old_typer,
            ibus=MagicMock(),
            method="auto",
            auto_fallback=True,
            lock=threading.Lock(),
            is_idle=lambda: False,
            state=lambda: state,
            shutdown=threading.Event(),
        )
        with patch("voiceio.typers.manager.typer_chain.select", return_value=fallback_typer):
            mgr.type_with_fallback("hello")

        fallback_typer.type_text.assert_called_once_with("hello")
        assert (mgr.typer is fallback_typer) is should_swap

    def test_ibus_stderr_tail_handles_closed_file(self, tmp_path):
        sess = IBusSession(
            lambda: MagicMock(is_gnome=True),
            is_idle=lambda: True,
            generation=lambda: 0,
            sources=MagicMock(),
        )
        path = tmp_path / "err.log"
        f = open(path, "w")
        f.close()
        sess._stderr_path = path
        sess._stderr_file = f
        assert sess.stderr_tail() == ""


class TestAdversarialConcurrencyRegressions:
    def test_cancel_while_final_pipeline_holds_apply_lock_does_not_deadlock(self):
        """Regression for AB-BA deadlock: cancel() acquires _hotkey_lock then
        session._apply_lock; session's final pass holds _apply_lock and calls
        _is_current(), which must not acquire _hotkey_lock."""
        from voiceio.core.pipeline import Pipeline, StageResult

        vio = _make_vio(streaming=True)
        in_pipeline = threading.Event()
        release_pipeline = threading.Event()

        class BlockingStage:
            name = "slow"
            final_only = True

            def __call__(self, text, ctx):
                in_pipeline.set()
                release_pipeline.wait(5)
                return StageResult(text)

        decoder = FakeDecoder()
        decoder.transcribe.return_value = "hello world"
        typer = MagicMock(spec=StreamingTyper)
        typer.name = "ibus"
        session = StreamingSession(
            decoder, typer, vio.recorder,
            pipeline=Pipeline([BlockingStage()]),
        )
        vio._state = DaemonState.RECORDING
        vio._recording = 1
        vio._session = session
        vio.recorder.stop.return_value = np.zeros(16000, dtype=np.float32)

        fin_done = threading.Event()
        orig_finish = vio._finish

        def tracked(*args):
            try:
                orig_finish(*args)
            finally:
                fin_done.set()

        vio._finish = tracked
        vio._do_stop()
        assert in_pipeline.wait(2), "pipeline stage never entered"

        cancel_done = threading.Event()
        t_cancel = threading.Thread(target=lambda: (vio.cancel(), cancel_done.set()))
        t_cancel.start()
        # Give cancel() a moment to acquire _hotkey_lock and block on _apply_lock
        time.sleep(0.05)
        release_pipeline.set()

        assert cancel_done.wait(2), "deadlock in cancel()"
        assert fin_done.wait(2), "deadlock in _finish()"
        assert vio._state is DaemonState.IDLE

    def test_do_stop_recorder_exception_never_strands_finalizing(self):
        """If recorder.stop() raises, the stop still completes (F14:
        transactional): a finalizer runs with no audio (the interim text
        is what is kept) and ends FINALIZING; the daemon is never left
        RECORDING with capture gone, nor FINALIZING with no finalizer."""
        vio = _make_vio(streaming=True)
        vio._state = DaemonState.RECORDING
        vio._recording = 3
        session = MagicMock()
        session.stop.return_value = ""
        session.interim_text = ""
        vio._session = session
        vio.recorder.stop.side_effect = OSError("device disconnected")

        vio._do_stop()

        session.detach.assert_called_once()
        for _ in range(100):
            if vio._state is DaemonState.IDLE:
                break
            time.sleep(0.02)
        assert vio._state is DaemonState.IDLE
        assert vio._finalizing is None
        assert session.stop.call_args.args[0] is None   # no audio: never the live recorder

    def test_finalize_exception_after_cancel_discards_wav_and_clears_cancelled(self, tmp_path):
        from voiceio import retention

        vio = _make_vio(streaming=True)
        retention.RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
        wav = retention.RECORDINGS_DIR / "boom.wav"
        wav.write_bytes(b"RIFF")
        vio._retention_extra = lambda audio, context: {"audio": "boom.wav"}

        in_stop = threading.Event()
        release = threading.Event()
        session = MagicMock()
        session.interim_text = ""
        session.cancel.return_value = True

        def failing_stop(audio, speech=None):
            in_stop.set()
            release.wait(5)
            raise RuntimeError("decode exploded")

        session.stop.side_effect = failing_stop
        vio._state = DaemonState.RECORDING
        vio._recording = 2
        vio._session = session
        vio.recorder.stop.return_value = np.zeros(16000, dtype=np.float32)

        done = threading.Event()
        vio._typers.end.side_effect = lambda rid: done.set()
        vio._do_stop()
        assert in_stop.wait(2)
        vio.cancel()
        release.set()
        assert done.wait(2)

        assert not wav.exists(), "cancelled WAV was leaked after exception"
        assert not vio._cancelled, "cancelled generation leaked after exception"
        assert vio._state is DaemonState.IDLE

    def test_press_release_tail_cancel_property_sequences(self):
        """Property test over randomized press/release/tail-due/withdraw/cancel/
        auto-stop sequences: verifies _PendingStop, _held, _stop_announced,
        recording_id, and generation invariants under every hotkey mode."""
        rng = random.Random(20261129)
        for mode in ("toggle", "hold", "auto"):
            for latency_ms in (0, 120):
                vio = _make_vio(streaming=True)
                vio._hotkey_mode = mode
                vio.cfg.hotkey.mode = mode
                vio.cfg.hotkey.hold_ms = 200
                vio.cfg.hotkey.release_tail_ms = 50
                vio.cfg.audio.input_latency_ms = latency_ms
                vio._play_record_cue = MagicMock()
                vio._quiet = MagicMock()
                vio._quiet.stop.side_effect = lambda then=None: then and then()

                # Stub real timers so the property test is fast and deterministic
                scheduled: list[object] = []

                class FakeTimer:
                    def __init__(self, interval, fn, args=()):
                        self.interval = interval
                        self.fn = fn
                        self.args = args
                        self.daemon = True
                        self.cancelled = False
                        scheduled.append(self)

                    def start(self):
                        pass

                    def cancel(self):
                        self.cancelled = True

                def fake_start():
                    rid = vio._begin_recording()
                    vio._record_start = time.monotonic()
                    vio._session = MagicMock()
                    vio._session.mark_cancelled.return_value = True
                    return rid

                def fake_stop():
                    vio._take_pending_stop()
                    gen, rid, _ = vio._get_sm().stop_recording(streaming=True)
                    vio._outputs.last = Output(0.0, rid)
                    vio._finalizing = vio._session
                    vio._session = None
                    return gen

                vio._do_start = fake_start
                vio._do_stop = fake_stop

                with patch("voiceio.app.threading.Timer", FakeTimer), \
                     patch("voiceio.app.tray"):
                    for _ in range(120):
                        # Bypass debounce randomly to test both debounced and live edges
                        if rng.random() < 0.7:
                            vio._last_hotkey -= 2.0
                        op = rng.choice([
                            "press", "release_tap", "release_hold",
                            "hotkey", "tail_fire", "stale_tail_fire",
                            "cancel", "auto_stop", "finalize_done",
                        ])
                        if op == "press":
                            vio.on_hotkey_press()
                        elif op == "release_tap":
                            vio.on_hotkey_release()
                        elif op == "release_hold":
                            if vio._held is not None:
                                p_at, r = vio._held
                                vio._held = (p_at - 1.0, r)
                            vio.on_hotkey_release()
                        elif op == "hotkey":
                            vio.on_hotkey()
                        elif op == "tail_fire" and vio._pending_stop is not None:
                            vio._stop_due(vio._pending_stop)
                        elif op == "stale_tail_fire" and scheduled:
                            stale = rng.choice(scheduled)
                            vio._stop_due(stale.args[0])
                        elif op == "cancel":
                            vio.cancel()
                        elif op == "auto_stop":
                            vio._request_stop()
                        elif op == "finalize_done" and vio._state is DaemonState.FINALIZING:
                            sm = vio._get_sm()
                            sm.finish_finalizing(sm.generation)
                            vio._finalizing = None

                        # Core invariants after EVERY event:
                        if vio._state is not DaemonState.RECORDING:
                            assert vio._stop_pending_for() is None
                            assert vio._stop_announced == 0
                        if mode == "toggle":
                            assert vio._held is None

