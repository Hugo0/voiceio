"""Regressions for the 1.25.3 core audit: recording state machine, streaming
output and hotkeys (findings F1, F5, F10–F19, F30–F36)."""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from fakes import FakeDecoder

from voiceio.display import TypedText
from voiceio.state import DaemonState
from voiceio.streaming import StreamingSession
from voiceio.typers.base import TyperBackend


@pytest.fixture(autouse=True)
def _no_settle(monkeypatch):
    import voiceio.display as display_mod
    monkeypatch.setattr(display_mod, "DELETE_SETTLE_SECS", 0.0)


class _Screen:
    """A keystroke typer over windows: keys land in the focused one."""

    name = "sim"

    def __init__(self):
        self.windows = {"A": "", "B": "123456"}
        self.focus = "A"
        self.fail_type = False

    def probe(self):
        return MagicMock(ok=True)

    def type_text(self, text):
        if self.fail_type:
            raise OSError("helper died")
        self.windows[self.focus] += text

    def delete_chars(self, n):
        w = self.windows[self.focus]
        self.windows[self.focus] = w[:-n] if n else w


def _display(screen, probe=None):
    return TypedText(screen, focus_probe=probe or (lambda: screen.focus))


def _drafts(display, text):
    """Two drafts that agree: every word of `text` is typed."""
    display.apply(text)
    display.apply(text)


# ── F1: never delete in a window other than the one typed into ─────────

def test_f1_final_correction_after_focus_moved_deletes_nothing():
    screen = _Screen()
    d = _display(screen)
    _drafts(d, "abc")
    screen.focus = "B"
    d.apply("def", final=True)
    assert screen.windows == {"A": "abc", "B": "123456"}


def test_f1_focus_moved_types_only_new_words():
    screen = _Screen()
    d = _display(screen)
    _drafts(d, "one two three")
    screen.focus = "B"
    d.apply("One, two, tree four", final=True)
    assert screen.windows["A"] == "one two three"
    assert screen.windows["B"] == "123456 four"
    assert d.text == "one two three four"


def test_f1_focus_unknown_after_known_is_not_safe():
    screen = _Screen()
    answers = iter(["A", None])
    d = _display(screen, probe=lambda: next(answers, None))
    _drafts(d, "abc")
    d.apply("xyz", final=True)
    assert screen.windows["A"] == "abc"


def test_f1_focus_moved_away_and_back_stays_unsafe():
    screen = _Screen()
    d = _display(screen)
    _drafts(d, "one two three")
    screen.focus = "B"
    _drafts(d, "one two three four")      # appended into B (as before)
    screen.focus = "A"
    d.apply("one two tree four", final=True)
    assert screen.windows["A"] == "one two three"


def test_f1_cancel_after_focus_moved_deletes_nothing():
    screen = _Screen()
    d = _display(screen)
    _drafts(d, "abc")
    screen.focus = "B"
    d.clear()
    assert screen.windows == {"A": "abc", "B": "123456"}
    assert d.text == ""


def test_f1_same_window_correction_unchanged():
    screen = _Screen()
    d = _display(screen)
    _drafts(d, "abc")
    d.apply("abd", final=True)
    assert screen.windows["A"] == "abd"
    d2 = _display(screen)
    screen.windows["A"] = ""
    _drafts(d2, "one")
    _drafts(d2, "two")                    # short-text replacement
    assert screen.windows["A"] == "two"


def test_f1_no_focus_detection_keeps_todays_behaviour():
    screen = _Screen()
    d = _display(screen, probe=lambda: None)
    _drafts(d, "abc")
    screen.focus = "B"                 # unknowable: corrected as before
    d.apply("abd", final=True)
    assert screen.windows["B"] == "12345d"


# ── F5: a deletion is recorded as soon as it is confirmed ──────────────

def test_f5_failed_type_after_delete_never_deletes_user_text():
    screen = _Screen()
    screen.windows["A"] = "123456"
    d = _display(screen)
    _drafts(d, "abc")
    assert screen.windows["A"] == "123456abc"
    screen.fail_type = True
    with pytest.raises(OSError):
        _drafts(d, "xyz")                 # deletes abc, then typing fails
    assert screen.windows["A"] == "123456"
    screen.fail_type = False
    d.apply("ghi", final=True)
    assert screen.windows["A"] == "123456ghi"


def test_f5_partial_type_blocks_later_deletes():
    screen = _Screen()
    d = _display(screen)
    d.apply("one two three")

    def half(text):
        screen.windows[screen.focus] += text[: len(text) // 2]
        raise OSError("died halfway")

    screen.type_text = half
    with pytest.raises(OSError):
        d.apply("one two three four five")
    screen.type_text = _Screen.type_text.__get__(screen)
    before = screen.windows["A"]
    d.apply("won two", final=True)
    assert screen.windows["A"].startswith(before)


# ── streaming session helpers ──────────────────────────────────────────

def _recorder(samples=32000):
    rec = MagicMock()
    rec.sample_rate = 16000
    rec.get_audio_so_far.return_value = np.full(samples, 0.1, dtype=np.float32)
    return rec


def _session(text="hello world", typer=None, recorder=None, pipeline=None, **kw):
    dec = FakeDecoder()
    dec.transcribe.return_value = text
    typer = typer or MagicMock(spec=TyperBackend)
    return StreamingSession(dec, typer, recorder or _recorder(), pipeline=pipeline, **kw)


# ── F10: an old finalizer never edits the next dictation's text ────────

def test_f10_next_session_shows_nothing_until_previous_is_done():
    a = _session()
    b_typer = MagicMock(spec=TyperBackend)
    b = _session("dog", typer=b_typer)
    b.set_after(a)
    b._process_and_display("dog", np.zeros(16000, np.float32), final=False)
    b_typer.type_text.assert_not_called()
    a.finish_output()
    for _ in range(2):      # two drafts that agree
        b._process_and_display("dog", np.zeros(16000, np.float32), final=False)
    b_typer.type_text.assert_called_once_with("dog")


def test_f10_final_waits_for_previous(monkeypatch):
    import voiceio.streaming as st
    monkeypatch.setattr(st, "_PRIOR_OUTPUT_WAIT_SECS", 2.0)
    a = _session()
    b_typer = MagicMock(spec=TyperBackend)
    b = _session("dog", typer=b_typer)
    b.set_after(a)
    threading.Timer(0.2, a.finish_output).start()
    t0 = time.monotonic()
    b._process_and_display("dog", np.zeros(16000, np.float32), final=True)
    assert time.monotonic() - t0 >= 0.15
    b_typer.type_text.assert_called_once_with("dog")


def test_f10_app_chains_the_new_session_after_the_finalizing_one():
    vio = _vio(streaming=True)
    prior = MagicMock()
    vio._finalizing = prior
    vio._state = DaemonState.FINALIZING
    new = MagicMock()
    with patch.object(vio.engine, "session", return_value=new):
        vio._do_start()
    new.set_after.assert_called_once_with(prior)


# ── F11: a stopped session never reads the live recorder ───────────────

def test_f11_stop_with_no_snapshot_never_reads_the_recorder():
    rec = _recorder()
    s = _session(recorder=rec)
    rec.get_audio_so_far.reset_mock()
    s.stop(None)
    rec.get_audio_so_far.assert_not_called()
    s._decoder.transcribe.assert_not_called()


def test_f11_detach_ends_interims_at_once():
    rec = _recorder()
    s = _session(recorder=rec)
    s.detach()
    s._transcribe_and_apply()
    rec.get_audio_so_far.assert_not_called()


# ── F12: cancel is never stuck behind a slow pipeline ──────────────────

def test_f12_cancel_during_slow_pipeline_wins():
    in_pipe, release = threading.Event(), threading.Event()

    class Slow:
        def __call__(self, text, final=False):
            if final:
                in_pipe.set()
                release.wait(5)
            return MagicMock(text=text, abort=False, timings={})

    typer = MagicMock(spec=TyperBackend)
    s = _session("secret words", typer=typer, pipeline=Slow())
    audio = np.full(32000, 0.1, np.float32)
    t = threading.Thread(target=s.stop, args=(audio,))
    t.start()
    assert in_pipe.wait(2)
    t0 = time.monotonic()
    assert s.cancel() is True
    assert time.monotonic() - t0 < 1.0
    release.set()
    t.join(5)
    typer.type_text.assert_not_called()


def test_f12_batch_cancel_after_claim_is_a_no_op():
    vio = _vio(streaming=False)
    sm = vio._get_sm()
    vio._state = DaemonState.RECORDING
    gen, rid, _ = sm.stop_recording(streaming=False)
    sm.begin_batch(gen)
    vio.engine.transcribe = MagicMock(return_value=MagicMock(
        text="hi there", raw="hi there", segments=(), latency={}, abort=False))
    typed = []
    vio._typers.type_with_fallback = lambda text: (vio.cancel(), typed.append(text))
    with patch.object(vio.engine, "commit"):
        vio._finish(np.full(16000, 0.1, np.float32), gen, rid, 1.0)
    assert typed == ["hi there"]
    assert not sm.cancelled, "a cancel after the claim must leave no entry behind"


# ── F13: a failed cancel still disposes of the recording ───────────────

def test_f13_session_cancel_survives_a_failing_clear():
    typer = MagicMock(spec=TyperBackend)
    typer.delete_chars.side_effect = OSError("helper gone")
    s = _session(typer=typer)
    s._display.text = "private words"
    assert s.cancel() is True
    assert s.output_done.is_set()


def test_f13_app_cancel_ends_the_recording_even_if_cleanup_raises():
    vio = _vio(streaming=True)
    vio._state = DaemonState.RECORDING
    vio._recording = 7
    session = MagicMock()
    session.cancel.side_effect = RuntimeError("boom")
    vio._session = session
    with patch.object(vio, "_end_recording") as end:
        vio.cancel()
    end.assert_called_once_with(7)
    assert vio._state is DaemonState.IDLE


# ── F14: start and stop are transactional ──────────────────────────────

def test_f14_bad_corrections_file_does_not_block_recording():
    vio = _vio(streaming=False)
    with patch.object(vio.engine, "bias", side_effect=UnicodeDecodeError("utf-8", b"", 0, 1, "x")):
        vio._do_start()
    assert vio._state is DaemonState.RECORDING
    vio.recorder.start.assert_called_once()


def test_f14_failed_start_rolls_back():
    vio = _vio(streaming=False)
    vio.recorder.start.side_effect = OSError("no device")
    with patch.object(vio, "_end_recording") as end:
        vio._do_start()
    assert vio._state is DaemonState.IDLE
    end.assert_called_once_with(vio._recording)


def test_f14_failing_final_context_does_not_strand_recording():
    vio = _vio(streaming=False)
    vio._do_start()
    vio.recorder.stop.return_value = None
    with patch.object(vio.engine, "prepare_final", side_effect=UnicodeDecodeError(
            "utf-8", b"", 0, 1, "x")):
        vio._do_stop()
    assert vio._state is DaemonState.IDLE


def test_f14_socket_handler_exception_keeps_listening(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("unix socket")
    from voiceio.hotkeys import socket_backend
    monkeypatch.setattr(socket_backend, "SOCKET_PATH", Path(f"/tmp/vio-{os.getpid()}.sock"))
    hk = socket_backend.SocketHotkey()
    calls = []
    hk.start("ctrl+alt+v", lambda: calls.append("toggle"))
    hk.handle("cancel", lambda: (_ for _ in ()).throw(RuntimeError("bad")))
    try:
        socket_backend.send_command("cancel")
        time.sleep(0.2)
        socket_backend.send_command("toggle")
        for _ in range(50):
            if calls:
                break
            time.sleep(0.02)
    finally:
        hk.stop()
    assert calls == ["toggle"]


# ── F15: hotkey timing is taken at the event ───────────────────────────

def test_f15_release_uses_the_event_time():
    vio = _vio(streaming=False)
    vio._hotkey_mode = "auto"
    t0 = time.monotonic()
    vio.on_hotkey_press(at=t0)
    assert vio._state is DaemonState.RECORDING
    vio.on_hotkey_release(at=t0 + 0.05)      # a tap, however late it is handled
    assert vio._pending_stop is None


def test_f15_socket_press_waiting_on_a_slow_start_is_debounced():
    vio = _vio(streaming=False)
    started = threading.Event()
    real = vio._do_start

    def slow_start():
        started.set()
        time.sleep(1.0)
        real()

    vio._do_start = slow_start
    t = threading.Thread(target=vio.on_hotkey_press)
    t.start()
    assert started.wait(2)
    vio.on_hotkey()                          # the DE shortcut for the same press
    t.join(5)
    assert vio._state is DaemonState.RECORDING


def test_f15_evdev_reader_not_blocked_by_slow_handler(tmp_path):
    from test_evdev_hotplug import _ECODES, _FakeDevice, _FakeEvent, _make_fake_evdev

    from voiceio.hotkeys.evdev import EvdevHotkey
    ev0 = tmp_path / "event0"
    ev0.write_text("k")
    dev = _FakeDevice(str(ev0))
    fake = _make_fake_evdev({str(ev0): dev}, {})
    got = {}
    released = threading.Event()

    def on_press(at=None):
        got["press"] = at
        time.sleep(0.5)                      # a cold mic start

    def on_release(at=None):
        got["release"] = at
        released.set()

    hk = EvdevHotkey(rescan_secs=0, input_dir=tmp_path)
    with patch.dict(sys.modules, {"evdev": fake}):
        hk.start("ctrl+v", on_press, on_release)
        try:
            dev.push(_FakeEvent(_ECODES.KEY_LEFTCTRL, 1), _FakeEvent(_ECODES.KEY_V, 1))
            time.sleep(0.05)
            dev.push(_FakeEvent(_ECODES.KEY_V, 0))
            assert released.wait(3)
        finally:
            hk.stop()
    assert got["release"] - got["press"] < 0.3


# ── F16: synthetic keystrokes never trigger recording ──────────────────

def test_f16_modifier_on_one_device_and_key_on_another_is_no_chord():
    from voiceio.hotkeys.evdev import _Combo
    CTRL, ALT, V = 29, 56, 47
    combo = _Combo(V, [{CTRL}, {ALT}])
    combo.feed(ALT, 1, 1.0, "physical")
    combo.feed(CTRL, 1, 1.0, "ydotoold")
    assert combo.feed(V, 1, 1.0, "ydotoold") is None


def test_f16_injector_devices_are_ignored(tmp_path):
    from test_evdev_hotplug import _FakeDevice, _make_fake_evdev

    from voiceio.hotkeys.evdev import EvdevHotkey
    ev0 = tmp_path / "event0"
    ev0.write_text("k")
    fake = _make_fake_evdev({str(ev0): _FakeDevice(str(ev0), name="ydotoold virtual device")}, {})
    hk = EvdevHotkey(rescan_secs=0, input_dir=tmp_path)
    with patch.dict(sys.modules, {"evdev": fake}):
        with pytest.raises(RuntimeError):
            hk.start("ctrl+alt+v", lambda: None)


# ── F17: auto-stop is bound to its recording, never debounced away ─────

def test_f17_early_auto_stop_is_not_debounced():
    vio = _vio(streaming=False)
    vio._do_start()
    vio._last_hotkey = time.monotonic()      # pressed just now
    vio.recorder.stop.return_value = None
    vio._request_stop(vio._recording)
    assert vio._state is DaemonState.IDLE


def test_f17_stale_auto_stop_leaves_the_next_recording_alone():
    vio = _vio(streaming=False)
    vio._do_start()
    old = vio._recording
    vio.cancel()
    vio._do_start()
    vio._request_stop(old)
    assert vio._state is DaemonState.RECORDING


# ── F18: a keyboard unplugged mid-hold releases the hotkey ─────────────

def test_f18_disconnect_of_the_holding_keyboard_releases():
    from voiceio.hotkeys.evdev import _Combo
    CTRL, V = 29, 47
    combo = _Combo(V, [{CTRL}])
    combo.feed(CTRL, 1, 1.0, "kbd1")
    assert combo.feed(V, 1, 1.0, "kbd1") == "press"
    assert combo.clear_pressed("kbd2") is None
    assert combo.clear_pressed("kbd1") == "release"
    assert combo.feed(V, 0, 1.1, "kbd2") is None    # another keyboard's V


# ── F19: the PID lock counts only on the file at the path ──────────────

def test_f19_lock_on_an_unlinked_pid_file_is_retried(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("fcntl")
    from voiceio import config, pidlock
    from voiceio.app import VoiceIO
    pid = tmp_path / "voiceio.pid"
    monkeypatch.setattr(config, "PID_PATH", pid)
    real_lock = pidlock.lock_pid_file
    unlinked = []

    def lock_then_race(fd):
        real_lock(fd)
        if not unlinked:                      # the old daemon unlinks meanwhile
            unlinked.append(1)
            pid.unlink()

    monkeypatch.setattr(pidlock, "lock_pid_file", lock_then_race)
    vio = VoiceIO.__new__(VoiceIO)
    assert vio._lock_pid_file()
    assert pidlock.is_current_file(vio._pid_fd, pid)
    vio._pid_fd.close()


# ── F30–F33: decoded text is never lost ────────────────────────────────

def test_f30_frozen_text_survives_a_failed_tail():
    typer = MagicMock(spec=TyperBackend)
    s = _session(typer=typer)
    s._frozen_raw = "the frozen part"
    s._frozen_samples = 16000
    s._decoder.transcribe.side_effect = RuntimeError("decode timeout")
    out = s.stop(np.full(48000, 0.1, np.float32))
    assert out == "the frozen part"
    typer.type_text.assert_called_with("the frozen part")


def test_f31_failed_final_injection_still_returns_the_text():
    typer = MagicMock(spec=TyperBackend)
    typer.type_text.side_effect = OSError("helper died")
    s = _session("final words", typer=typer)
    out = s.stop(np.full(32000, 0.1, np.float32))
    assert out == "final words"
    assert s.delivery_failed


def test_f31_app_keeps_undelivered_text_in_history():
    vio = _vio(streaming=True)
    session = MagicMock()
    session.stop.return_value = "final words"
    session.delivery_failed = True
    session.interim_text = ""
    session.final_latency = {}
    session.trace = []
    sm = vio._get_sm()
    vio._state = DaemonState.RECORDING
    gen, rid, _ = sm.stop_recording(streaming=True)
    with patch.object(vio.engine, "commit") as commit, \
            patch.object(vio, "_notify_delivery_failed") as notify:
        vio._finish(None, gen, rid, 1.0, session=session)
    assert commit.call_args.args[0] == "final words"
    assert commit.call_args.kwargs["extra"]["delivery_failed"] is True
    notify.assert_called_once()


def test_f32_short_take_the_recorder_kept_is_decoded():
    s = _session("yes")
    out = s.stop(np.full(int(0.4 * 16000), 0.1, np.float32))
    assert out == "yes"


def test_f33_empty_final_takes_back_the_interim():
    class Drop:
        def __call__(self, text, final=False):
            return MagicMock(text="" if final else text, abort=False, timings={})

    typer = MagicMock(spec=TyperBackend)
    s = _session("Um.", typer=typer, pipeline=Drop())
    s._display.text = "early"
    out = s.stop(np.full(32000, 0.1, np.float32))
    typer.delete_chars.assert_called_once_with(5)
    assert out == ""


# ── F35: superseded results are kept, never the latest ─────────────────

def test_f35_superseded_batch_result_goes_to_history():
    vio = _vio(streaming=False)
    sm = vio._get_sm()
    vio._state = DaemonState.RECORDING
    gen, rid, _ = sm.stop_recording(streaming=False)
    sm.generation += 1                       # a newer stop
    vio.engine.transcribe = MagicMock(return_value=MagicMock(
        text="older words", raw="older words", segments=(), latency={}, abort=False))
    vio._typers.type_with_fallback = MagicMock()
    with patch.object(vio.engine, "commit") as commit:
        vio._finish(np.full(16000, 0.1, np.float32), gen, rid, 1.0)
    vio._typers.type_with_fallback.assert_not_called()
    assert commit.call_args.args[0] == "older words"
    assert commit.call_args.kwargs["extra"]["superseded"] is True


def test_f35_paste_last_skips_superseded_entries(tmp_path):
    from voiceio import history
    p = tmp_path / "h.jsonl"
    history.append("newest", path=p)
    history.append("older", extra={"superseded": True}, path=p)
    assert history.last_text(p) == "newest"


# ── F36: shutdown waits for output, publishes busy while batch types ───

def test_f36_batch_in_flight_is_published_busy(monkeypatch):
    import voiceio.app as app_mod
    written = []
    monkeypatch.setattr(app_mod, "_write_state_file", written.append)
    vio = _vio(streaming=False)
    vio._publishes_state = True
    vio._get_sm().begin_batch(1)
    vio._publish_state(DaemonState.IDLE)
    assert written[-1] == "finalizing"
    vio._get_sm().end_batch(1)
    vio._republish_idle()
    assert written[-1] == "idle"


def test_f36_shutdown_drops_pending_stop_and_new_presses():
    vio = _vio(streaming=False)
    vio._do_start()
    vio._stop_after(5000, announce=False)
    timer = vio._pending_stop.timer
    vio._close_dictation()
    assert vio._pending_stop is None and timer.finished.is_set()
    vio._last_hotkey = 0
    vio.cancel()
    vio.on_hotkey()
    assert vio._state is DaemonState.IDLE


# ── shared app fixture ─────────────────────────────────────────────────

def _vio(streaming: bool):
    from voiceio.app import VoiceIO
    from voiceio.config import Config
    hk = MagicMock()
    hk.name = "socket"
    typer = MagicMock()
    typer.name = "clipboard"
    with patch("voiceio.app.hotkey_chain.select", return_value=hk), \
            patch("voiceio.app.typer_chain.select", return_value=typer), \
            patch("voiceio.app.build_decoder", return_value=FakeDecoder()), \
            patch("voiceio.app.plat.detect") as det:
        det.return_value = MagicMock(display_server="wayland", desktop="gnome")
        cfg = Config()
        cfg.output.copy_to_clipboard = "off"
        cfg.output.streaming = streaming
        cfg.feedback.sound_enabled = False
        cfg.audio.input_latency_ms = 0
        vio = VoiceIO(cfg)
    vio.recorder = MagicMock()
    vio.recorder.sample_rate = 16000
    vio.recorder.stream_health.return_value = (True, "")
    vio.recorder.is_zombie.return_value = False
    vio.recorder.preflight_stalled.return_value = False
    vio.recorder.has_signal.return_value = True
    vio.recorder.stop.return_value = None
    vio._idle_audio = MagicMock()
    vio._idle_audio.ensure_open.return_value = False
    vio._quiet = MagicMock()
    vio._spool = MagicMock()
    vio._typers = MagicMock()
    return vio


# ── F7: one BackSpace per grapheme cluster ─────────────────────────────

@pytest.mark.parametrize("cluster", [
    "é",                                   # é as e + combining acute
    "\U0001F44D\U0001F3FD",                       # thumbs up, skin tone
    "\U0001F468‍\U0001F469‍\U0001F467",  # ZWJ family
    "\U0001F1EA\U0001F1F8",                       # flag (two regional indicators)
])
def test_f7_cancel_sends_one_backspace_per_cluster(cluster):
    from voiceio.display import grapheme_len
    assert grapheme_len(cluster) == 1
    typer = MagicMock(spec=TyperBackend)
    d = TypedText(typer, focus_probe=lambda: None)
    _drafts(d, "ok " + cluster)
    d.clear()
    typer.delete_chars.assert_called_once_with(4)


def test_f7_final_diff_never_splits_a_cluster():
    typer = MagicMock(spec=TyperBackend)
    d = TypedText(typer, focus_probe=lambda: None)
    d.text = "caf" + "é"
    d.apply("caf" + "è", final=True)       # accent changed
    typer.delete_chars.assert_called_once_with(1)
    typer.type_text.assert_called_once_with("è")


def test_f7_flags_pair_up_in_sequence():
    from voiceio.display import grapheme_len
    assert grapheme_len("\U0001F1EA\U0001F1F8\U0001F1EB\U0001F1F7") == 2
    assert grapheme_len("a\r\nb") == 3


# ── F34: each final post-processes with its own recording's context ────

def test_f34_overlapping_finals_keep_their_own_context():
    from voiceio.config import Config
    from voiceio.core.engine import Engine
    pc = MagicMock()
    eng = Engine.from_config(Config(), decoder=FakeDecoder(), postcorrect=pc)
    seen = []
    inside, release = threading.Event(), threading.Event()

    def final_a():
        with eng.final_pass("window A"):
            inside.set()
            release.wait(5)
            seen.append(pc.set_context.call_args.kwargs["title"])

    def final_b():
        with eng.final_pass("window B"):
            seen.append(pc.set_context.call_args.kwargs["title"])

    a = threading.Thread(target=final_a)
    a.start()
    assert inside.wait(2)
    b = threading.Thread(target=final_b)
    b.start()
    time.sleep(0.1)                           # B's final wants its context now
    release.set()
    a.join(5)
    b.join(5)
    assert seen == ["window A", "window B"]


def test_f34_streaming_final_pipeline_runs_inside_the_context():
    order = []

    class Ctx:
        def __enter__(self):
            order.append("enter")

        def __exit__(self, *a):
            order.append("exit")

    class Pipe:
        def __call__(self, text, final=False):
            order.append("pipeline")
            return MagicMock(text=text, abort=False, timings={})

    s = _session("words", pipeline=Pipe())
    s.set_final_context(Ctx)
    s.stop(np.full(32000, 0.1, np.float32))
    assert order == ["enter", "pipeline", "exit"]
