"""Deterministic seeded property and chaos simulations for core invariants."""
from __future__ import annotations

import random
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from fakes import FakeDecoder

from voiceio.audio_source import PushAudioSource, SpeechSpans
from voiceio.display import TypedText
from voiceio.ibus.pending import PendingBuffer
from voiceio.ibus.textlimit import (
    MAX_TEXT_BYTES,
    TRUNCATION_MARK,
    commit_secs,
    split_utf8,
    tail_utf8,
)
from voiceio.idle_audio import MODES, NEVER_GRACE_SECS, IdleAudio
from voiceio.streaming import StreamingSession
from voiceio.typers.base import StreamingTyper, TyperBackend


# ── Wayland UTF-8 size-bound invariants ─────────────────────────────────


def test_split_and_tail_utf8_property_invariants():
    """Fuzz ASCII, multi-byte CJK, 4-byte emoji, NFD combining marks, and
    spaces — including multi-chunk payloads exceeding MAX_TEXT_BYTES (2048):
    1. split_utf8 concatenates back to the exact original string.
    2. Every chunk and every tail_utf8 result is <= limit UTF-8 bytes.
    3. Truncated tail_utf8 starts with TRUNCATION_MARK and its suffix is a real
       trailing suffix of the original text.
    4. commit_secs is 0 iff at most 1 chunk is needed (and > 0 is actually hit).
    """
    rng = random.Random(20261128)
    alphabet = (
        list("abcXYZ 012.,!?")
        + ["e\u0301", "n\u0303", "u\u0308", "中", "文", "語", "🚀", "🧪", "👩‍💻", "—", "…"]
    )
    multi_chunk_hits = 0

    for idx in range(250):
        # Guarantee plenty of strings above MAX_TEXT_BYTES (2048 bytes)
        n = rng.randint(1200, 3000) if idx % 5 == 0 else rng.randint(0, 600)
        text = "".join(rng.choice(alphabet) for _ in range(n))
        limit = MAX_TEXT_BYTES if idx % 5 == 0 else rng.choice([16, 32, 64, 256, MAX_TEXT_BYTES])

        chunks = split_utf8(text, limit=limit)
        assert "".join(chunks) == text
        for ch in chunks:
            encoded = ch.encode("utf-8")
            assert 0 < len(encoded) <= limit

        preview = tail_utf8(text, limit=limit)
        assert len(preview.encode("utf-8")) <= limit
        if len(text.encode("utf-8")) <= limit:
            assert preview == text
        else:
            assert preview.startswith(TRUNCATION_MARK)
            tail = preview[len(TRUNCATION_MARK):]
            assert tail and text.endswith(tail)

        secs = commit_secs(text)
        default_chunks = split_utf8(text)
        if len(default_chunks) <= 1:
            assert secs == 0.0
        else:
            multi_chunk_hits += 1
            assert secs > 0.0

    assert multi_chunk_hits >= 25, f"Multi-chunk path under-exercised: {multi_chunk_hits}"


# ── SpeechSpans algebraic invariants ────────────────────────────────────


def test_speech_spans_voiced_end_property_invariants():
    """Fuzz random recordings, VAD chunks, stop presses, and query windows.
    Verifies boundedness, exact trimming of silent tails past last_speech + pad,
    zero-length result for spans wholly in a silent tail, and deep-copy isolation.
    """
    rng = random.Random(20261129)
    sr = 16000
    pad = int(0.4 * sr)
    trimmed_hits = 0
    silent_tail_zero_hits = 0

    for _ in range(250):
        unchecked = rng.choice([0, 0, 4000, 16000])
        spans = SpeechSpans(sr, unchecked=unchecked)
        raw_spans: list[tuple[int, int]] = [(0, unchecked)] if unchecked > 0 else []
        pos = unchecked
        for _chunk in range(rng.randint(0, 25)):
            step = rng.randint(320, 4800)
            is_speech = rng.random() < 0.45
            spans.mark(pos, pos + step, is_speech)
            if is_speech:
                raw_spans.append((pos, pos + step))
            pos += step

        total = pos + rng.choice([0, 0, 1600])  # optionally some unjudged audio
        if rng.random() < 0.8 and total > 0:
            spans.press = rng.randint(0, total)

        orig_press = spans.press
        orig_heard = spans.heard
        orig_checked = spans._checked
        orig_spans = [list(s) for s in spans._spans]
        snap = spans.copy()

        for _q in range(10):
            start = rng.randint(0, max(0, total))
            end = rng.randint(start, max(start, total))
            ve = spans.voiced_end(start, end)

            # Boundedness
            assert start <= ve <= end

            # Exact oracle check against the specification. Without a press
            # the tail starts where the last speech ends.
            press = spans.press if spans.press is not None else max(
                (e for _s, e in raw_spans), default=0)
            if spans._checked < end:
                assert ve == end
            elif not spans.heard:
                assert ve == start                      # no speech: decode nothing
            elif end - press <= pad:
                assert ve == end
            else:
                # Never cuts audio before the stop press
                if start <= press <= end:
                    assert ve >= press
                # Compute oracle limit from recorded speech spans
                speech_before_end = [e for s, e in raw_spans if s < end]
                if not speech_before_end:
                    expected = max(start, min(end, press))
                else:
                    last_e = max(speech_before_end)
                    if last_e > start or start < press:
                        expected = max(start, min(end, max(press, min(last_e, end) + pad)))
                    else:
                        expected = start  # span wholly inside silent tail
                assert ve == expected
                if ve < end:
                    trimmed_hits += 1
                if start >= press and ve == start and end > start:
                    silent_tail_zero_hits += 1

        # Deep-copy isolation: mutate original's spans (including adjacent merge) & press
        spans.mark(pos, pos + 1600, True)
        spans.press = None if orig_press is not None else 123
        assert snap.press == orig_press
        assert snap.heard == orig_heard
        assert snap._checked == orig_checked
        assert snap._spans == orig_spans

    assert trimmed_hits > 100, f"Trimming branch under-exercised: {trimmed_hits}"
    assert silent_tail_zero_hits > 20, f"Silent-tail zero-length branch under-exercised: {silent_tail_zero_hits}"


# ── TypedText screen-buffer equivalence invariants ──────────────────────


class _SimKeystrokeTyper:
    name = "sim-keystroke"

    def __init__(self) -> None:
        self.buf = ""

    def probe(self):
        return MagicMock(ok=True)

    def type_text(self, text: str) -> None:
        self.buf += text

    def delete_chars(self, n: int) -> None:
        assert 0 <= n <= len(self.buf), f"Attempted to delete {n} from {len(self.buf)} chars"
        self.buf = self.buf[:-n] if n else self.buf


class _SimPreeditTyper:
    name = "sim-ibus"

    def __init__(self) -> None:
        self.preedit = ""
        self.committed = ""

    def probe(self):
        return MagicMock(ok=True)

    def type_text(self, text: str) -> None:
        self.commit_text(text)

    def delete_chars(self, n: int) -> None:
        raise AssertionError("StreamingTyper.delete_chars should never be called")

    def update_preedit(self, text: str) -> None:
        self.preedit = text

    def commit_text(self, text: str) -> None:
        self.preedit = ""
        self.committed += text

    def clear_preedit(self) -> None:
        self.preedit = ""


def test_typed_text_converges_to_exact_final_text(monkeypatch):
    """Fuzz noisy interim hypotheses (punctuation flip-flops, rewrites,
    extensions, warmups, empty strings, commit_preview, and clear) on both
    keystroke and preedit typers."""
    import voiceio.display as display_mod

    monkeypatch.setattr(display_mod, "DELETE_SETTLE_SECS", 0.0)
    rng = random.Random(20261130)
    vocab = ["hello", "world", "voiceio", "dictation", "test", "comma", "period", "alpha", "beta"]
    punct = ["", "", "", ",", ".", "!", "?"]

    def make_phrase(n_words: int) -> str:
        words = []
        for _ in range(n_words):
            w = rng.choice(vocab)
            if rng.random() < 0.3:
                w = w.capitalize()
            words.append(w + rng.choice(punct))
        return " ".join(words)

    for _ in range(150):
        ks = _SimKeystrokeTyper()
        pe = _SimPreeditTyper()
        assert isinstance(ks, TyperBackend)
        assert isinstance(pe, StreamingTyper)
        t_ks = TypedText(ks)
        t_pe = TypedText(pe)

        base_words = [rng.choice(vocab) for _ in range(rng.randint(1, 10))]
        for step in range(rng.randint(1, 8)):
            k = min(len(base_words), step + 1)
            if rng.random() < 0.6:
                hyp = " ".join(
                    (w.capitalize() if rng.random() < 0.3 else w) + rng.choice(punct)
                    for w in base_words[:k]
                )
            else:
                hyp = make_phrase(rng.randint(1, 6))
            t_ks.apply(hyp, final=False)
            t_pe.apply(hyp, final=False)
            assert ks.buf == t_ks.text
            assert pe.preedit == t_pe.text

        end_mode = rng.choice(["final", "final", "final", "clear", "commit_preview", "final_empty"])
        if end_mode == "clear":
            t_ks.clear()
            t_pe.clear()
            assert ks.buf == "" and t_ks.text == ""
            assert pe.preedit == "" and pe.committed == "" and t_pe.text == ""
        elif end_mode == "commit_preview":
            expected_pe = pe.preedit
            expected_ks = ks.buf
            t_ks.commit_preview()
            t_pe.commit_preview()
            assert ks.buf == expected_ks
            assert pe.committed == expected_pe
        elif end_mode == "final_empty":
            t_ks.apply("", final=True)
            t_pe.apply("", final=True)
            assert ks.buf == "" and t_ks.text == ""
            assert pe.committed == "" and pe.preedit == "" and t_pe.text == ""
        else:
            final_text = make_phrase(rng.randint(1, 10))
            t_ks.apply(final_text, final=True)
            t_pe.apply(final_text, final=True)
            assert ks.buf == final_text and t_ks.text == final_text
            assert pe.committed == final_text and pe.preedit == "" and t_pe.text == final_text


# ── PendingBuffer monotonicity, exact boundary, & expiry invariants ─────


def test_pending_buffer_expiry_and_order_property():
    rng = random.Random(20261201)
    for _ in range(150):
        max_age = rng.uniform(0.1, 10.0)
        buf = PendingBuffer(max_age=max_age)
        items: list[tuple[float, str]] = []
        t = 100.0
        for i in range(rng.randint(0, 20)):
            t += rng.uniform(0.0, 2.0)
            msg = f"preedit:m{i}"
            buf.add(msg, now=t)
            items.append((t, msg))
        # Also test exact boundary (t_boundary == drain_at - max_age -> fresh)
        drain_at = t + rng.uniform(0.0, max_age * 1.5)
        boundary_ts = drain_at - max_age
        buf.add("preedit:exact", now=boundary_ts)
        items.append((boundary_ts, "preedit:exact"))

        drained = buf.drain_fresh(now=drain_at)
        expected = [m for ts, m in items if drain_at - ts <= max_age]
        assert drained == expected
        assert len(buf) == 0

        buf.add("preedit:dropped", now=drain_at)
        assert len(buf) == 1
        buf.clear()
        assert len(buf) == 0
        assert buf.drain_fresh(now=drain_at) == []


# ── IdleAudio exhaustive policy matrix & edge states ────────────────────


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("on_battery", [False, True])
@pytest.mark.parametrize("can_close", [False, True])
@pytest.mark.parametrize("parked", [False, True])
@pytest.mark.parametrize("elapsed", [None, 0.0, NEVER_GRACE_SECS + 1.0, 600.0])
def test_idle_audio_policy_matrix_is_consistent(mode, on_battery, can_close, parked, elapsed, monkeypatch):
    """Exhaustive 96-cell matrix over IdleAudio.tick() including initial
    _last_activity=None and _last_activity refresh while busy."""
    now = [1000.0]
    rec = MagicMock()
    rec.is_parked = parked
    rec.is_open = not parked

    def do_park():
        rec.is_parked = True
        rec.is_open = False

    def do_open():
        rec.is_parked = False
        rec.is_open = True

    rec.park.side_effect = do_park
    rec.open_stream.side_effect = do_open

    idle = IdleAudio(
        mode, warm_minutes=5.0,
        recorder=rec, cues=lambda: False,
        lock=threading.Lock(), can_close=lambda: can_close,
        on_battery=lambda: on_battery, clock=lambda: now[0],
    )
    idle._last_activity = None if elapsed is None else (now[0] - elapsed)

    monkeypatch.setattr("voiceio.feedback.close_cue_stream", lambda: False)
    idle.tick()

    if not can_close:
        rec.park.assert_not_called()
        rec.open_stream.assert_not_called()
        assert idle._last_activity == now[0]
        return

    should_be_open = (
        mode == "always"
        or (mode == "auto" and (not on_battery or (elapsed is not None and elapsed < 300.0)))
        or (mode == "never" and (elapsed is not None and elapsed < NEVER_GRACE_SECS))
    )
    assert rec.is_parked is (not should_be_open)


def test_idle_audio_unparked_dead_stream_and_lock_contention(monkeypatch):
    """An unparked-but-dead stream is left to the watchdog (not reopened by
    IdleAudio), and lock contention skips the tick without blocking."""
    rec = MagicMock(is_parked=False, is_open=False)
    lock = threading.Lock()
    idle = IdleAudio(
        "always", warm_minutes=5.0,
        recorder=rec, cues=lambda: False,
        lock=lock, can_close=lambda: True,
        on_battery=lambda: False, clock=lambda: 100.0,
    )
    monkeypatch.setattr("voiceio.feedback.close_cue_stream", lambda: False)
    idle.tick()
    rec.open_stream.assert_not_called()
    rec.park.assert_not_called()

    # Held lock -> tick skips without blocking
    with lock:
        idle.tick()
    rec.open_stream.assert_not_called()


# ── StreamingSession concurrent chaos ───────────────────────────────────


def test_streaming_session_concurrent_cancel_stop_and_set_typer_chaos(caplog):
    """Stress-test StreamingSession under concurrent audio push, VAD pauses,
    pause-freeze cuts, set_typer fallback, cancel (both winning and losing
    against stop), and stop. Verifies output invariants on BOTH typers and zero
    worker-thread exceptions."""
    rng = random.Random(20261202)
    cancel_won_hits = 0
    cancel_lost_hits = 0
    delivered_hits = 0

    for trial in range(20):
        src = PushAudioSource(16000, detect_pauses=False)
        typer = _SimPreeditTyper()
        alt_typer = _SimKeystrokeTyper()
        dec = FakeDecoder()
        stop_entered = threading.Event()

        def decode_fn(audio, final=False, **kw):
            if final:
                stop_entered.set()
                time.sleep(0.005)
            return f"words {len(audio)}"

        dec.transcribe.side_effect = decode_fn
        # Non-zero freeze_secs so pause-freezes can exercise _freeze_lock too
        session = StreamingSession(dec, typer, src, freeze_secs=4.0)
        session.start()

        push_done = threading.Event()

        def pusher():
            for _ in range(3):
                src.feed(np.full(8000, 0.1, dtype=np.float32))
                src.notify_speech_pause()
                time.sleep(0.002)
            push_done.set()

        t_push = threading.Thread(target=pusher, daemon=True)
        t_push.start()

        # Cover all 3 schedules: no cancel, cancel racing stop, cancel after stop commits
        schedule = trial % 3
        cancelled_res: list[bool] = []
        extra_threads: list[threading.Thread] = []

        if rng.random() < 0.5:
            extra_threads.append(threading.Thread(target=lambda: session.set_typer(alt_typer)))

        if schedule == 1:
            # Cancel races with stop
            extra_threads.append(threading.Thread(target=lambda: cancelled_res.append(session.cancel())))

        for t in extra_threads:
            t.start()

        push_done.wait(2)
        audio = src.get_audio_so_far()
        final_text = session.stop(audio)

        if schedule == 2:
            # Cancel after stop already committed -> must return False
            cancelled_res.append(session.cancel())

        for t in extra_threads:
            t.join(2)
            assert not t.is_alive()
        t_push.join(2)
        if session._worker_thread is not None:
            session._worker_thread.join(2)
            assert not session._worker_thread.is_alive()

        if cancelled_res and cancelled_res[0] is True:
            cancel_won_hits += 1
            assert typer.committed == ""
            assert alt_typer.buf == ""
        else:
            if cancelled_res and cancelled_res[0] is False:
                cancel_lost_hits += 1
            delivered_hits += 1
            assert final_text
            assert (typer.committed == final_text) or (alt_typer.buf == final_text)

        assert src._on_speech_pause is None

    assert cancel_won_hits >= 1
    assert cancel_lost_hits >= 1
    assert delivered_hits >= 1
    assert "Streaming transcribe/apply error" not in caplog.text
    assert "Final transcribe/apply error" not in caplog.text
