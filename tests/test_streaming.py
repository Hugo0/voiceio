"""Tests for streaming transcription with word-level append."""
from __future__ import annotations

import contextlib
import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, call

from fakes import FakeDecoder

from voiceio.typers.base import TyperBackend

import numpy as np
import pytest

from voiceio.display import _common_prefix_len, _word_match_len
from voiceio.streaming import StreamingSession
from voiceio.typers.base import HelperError, StreamingTyper


FIXTURES_DIR = Path(__file__).parent / "fixtures"


# --- _common_prefix_len ---

class TestCommonPrefixLen:
    def test_identical(self):
        assert _common_prefix_len("hello", "hello") == 5

    def test_partial(self):
        assert _common_prefix_len("hello world", "hello there") == 6

    def test_empty(self):
        assert _common_prefix_len("", "") == 0
        assert _common_prefix_len("", "hello") == 0

    def test_no_match(self):
        assert _common_prefix_len("abc", "xyz") == 0

    def test_prefix_of(self):
        assert _common_prefix_len("hello", "hello world") == 5


# --- _word_match_len ---

class TestWordMatchLen:
    def test_identical(self):
        assert _word_match_len(["hello", "world"], ["hello", "world"]) == 2

    def test_punctuation_ignored(self):
        assert _word_match_len(["Hello,"], ["Hello"]) == 1
        assert _word_match_len(["hello."], ["hello,"]) == 1
        assert _word_match_len(["Testing"], ["Testing,"]) == 1

    def test_case_ignored(self):
        assert _word_match_len(["Hello"], ["hello"]) == 1

    def test_partial_match(self):
        assert _word_match_len(
            ["hello", "world", "foo"],
            ["hello", "world", "bar"],
        ) == 2

    def test_no_match(self):
        assert _word_match_len(["hello"], ["goodbye"]) == 0

    def test_empty(self):
        assert _word_match_len([], ["hello"]) == 0
        assert _word_match_len(["hello"], []) == 0


# --- _apply_correction ---

class TestApplyCorrection:
    def _make_session(self):
        return StreamingSession(
            decoder=FakeDecoder(),
            typer=MagicMock(spec=TyperBackend),
            recorder=MagicMock(),
        )

    def test_initial_type(self):
        """First transcription: all but the last word, which is a guess."""
        s = self._make_session()
        s._apply_correction("Hello wor")
        s._display.typer.type_text.assert_called_once_with("Hello")
        s._apply_correction("Hello world")
        s._apply_correction("Hello world")
        assert s._display.typer.type_text.call_args_list[1:] == [call(" world")]
        s._display.typer.delete_chars.assert_not_called()
        assert s._display.text == "Hello world"

    def test_word_append(self):
        """New text extends typed words: append only new part."""
        s = self._make_session()
        s._display.text = "Hello world foo"  # >2 words to skip short-text path
        for _ in range(2):
            s._apply_correction("Hello, world, foo, how are you")
        s._display.typer.type_text.assert_called_once_with(" how are you")
        s._display.typer.delete_chars.assert_not_called()
        assert s._display.text == "Hello world foo how are you"

    def test_punct_change_still_appends(self):
        """Whisper changes commas - word match ignores this, appends new."""
        s = self._make_session()
        s._display.text = "Testing, testing, testing"  # >2 words
        for _ in range(2):
            s._apply_correction("Testing testing testing hello")
        s._display.typer.type_text.assert_called_once_with(" hello")
        s._display.typer.delete_chars.assert_not_called()

    def test_word_mismatch_skips(self):
        """Words don't match: skip entirely (no append, no delete)."""
        s = self._make_session()
        s._display.text = "Hello world foo"
        for _ in range(2):
            s._apply_correction("Hello world bar baz")
        # "foo" vs "bar" - mismatch at word 3 (matched 2 < 3 typed)
        s._display.typer.type_text.assert_not_called()
        s._display.typer.delete_chars.assert_not_called()
        assert s._display.text == "Hello world foo"

    def test_no_change(self):
        """Same text: nothing happens."""
        s = self._make_session()
        s._display.text = "Hello"
        s._apply_correction("Hello")
        s._display.typer.type_text.assert_not_called()
        s._display.typer.delete_chars.assert_not_called()

    def test_shorter_text_skips(self):
        """Shorter new text: skip (no deletions during streaming)."""
        s = self._make_session()
        s._display.text = "Hello world how are you"
        for _ in range(2):
            s._apply_correction("Hello world")
        # All words match but no new words → skip
        s._display.typer.type_text.assert_not_called()
        s._display.typer.delete_chars.assert_not_called()

    def test_final_allows_full_correction(self):
        """Final pass: char-level diff with deletions."""
        s = self._make_session()
        s._display.text = "Hello, world, how"
        s._apply_correction("Hello world how are you", final=True)
        # prefix="Hello" (5), delete 12, type " world how are you"
        s._display.typer.delete_chars.assert_called_once_with(12)
        s._display.typer.type_text.assert_called_once_with(" world how are you")
        assert s._display.text == "Hello world how are you"

    def test_final_no_change_needed(self):
        """Final pass with matching text: nothing happens."""
        s = self._make_session()
        s._display.text = "Hello world"
        s._apply_correction("Hello world", final=True)
        s._display.typer.type_text.assert_not_called()
        s._display.typer.delete_chars.assert_not_called()

    def test_no_deletions_after_warmup(self):
        """After initial warmup (>2 words), streaming never deletes where the
        session cannot tell which window has focus."""
        s = self._make_session()
        # Simulate warmup
        s._display.text = "Testing testing testing"
        s._display.typer.reset_mock()
        sequence = [
            "Testing testing testing hello hello hello",
            "Testing, testing, testing, hello, hello, hello. Testing.",
            "Testing testing hello hello testing testing",
            "Testing, testing, testing! Hello Hello.",
        ]
        for text in sequence:
            s._apply_correction(text)
            s._apply_correction(text)
        s._display.typer.delete_chars.assert_not_called()


# --- Realistic Whisper sequences ---

class TestWhisperSequence:
    def _simulate(self, transcriptions: list[str]) -> tuple[list, str]:
        s = StreamingSession(
            decoder=FakeDecoder(),
            typer=MagicMock(spec=TyperBackend),
            recorder=MagicMock(),
        )
        for text in transcriptions[:-1]:
            s._apply_correction(text)
        if transcriptions:
            s._apply_correction(transcriptions[-1], final=True)
        return s._display.typer.method_calls, s._display.text

    def test_stable_growth(self):
        """Text grows steadily."""
        calls, final = self._simulate([
            "Hello",
            "Hello world",
            "Hello world how are you",
        ])
        assert final == "Hello world how are you"

    def test_punct_flipflop_keeps_growing(self):
        """Punctuation flip-flops don't stop text from growing."""
        calls, final = self._simulate([
            "Testing, testing.",
            "Testing testing testing hello.",
            "Testing, testing, testing, hello, how are you.",
            "Testing testing testing hello how are you today.",
        ])
        # Final should match last transcription
        assert final == "Testing testing testing hello how are you today."

    def test_final_corrects_drift(self):
        """Final pass fixes accumulated formatting drift."""
        calls, final = self._simulate([
            "Testing testing",
            "Testing, testing, hello",    # append "hello"
            "Testing testing hello world", # append "world"
            "Testing, testing, hello, world, goodbye.",  # final: corrects
        ])
        assert final == "Testing, testing, hello, world, goodbye."


# --- Fixture-based tests ---

def _load_fixture(name: str) -> dict | None:
    path = FIXTURES_DIR / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def _get_fixture_names() -> list[str]:
    if not FIXTURES_DIR.exists():
        return []
    return [p.stem for p in FIXTURES_DIR.glob("*.json")]


@pytest.mark.parametrize("fixture_name", _get_fixture_names() or ["__skip__"])
def test_fixture_no_large_streaming_deletions(fixture_name):
    """Fixture: streaming only deletes during short-text warmup (≤2 words)."""
    if fixture_name == "__skip__":
        pytest.skip("No fixtures. Run: python tests/record_fixture.py <name>")

    fixture = _load_fixture(fixture_name)
    transcriptions = [w["text"] for w in fixture["windows"] if w["text"]]
    if not transcriptions:
        pytest.skip("Silent recording")

    s = StreamingSession(
        decoder=FakeDecoder(),
        typer=MagicMock(spec=TyperBackend),
        recorder=MagicMock(),
    )
    for text in transcriptions[:-1]:
        s._apply_correction(text)

    # Any streaming deletions should be small (short-text warmup only)
    for c in s._display.typer.delete_chars.call_args_list:
        assert c.args[0] <= 30, f"Large streaming deletion: {c.args[0]} chars"

    # Final pass
    s._apply_correction(transcriptions[-1], final=True)
    assert s._display.text == transcriptions[-1]


@pytest.mark.parametrize("fixture_name", _get_fixture_names() or ["__skip__"])
def test_fixture_final_text_correct(fixture_name):
    """Fixture: final typed text matches Whisper's last output."""
    if fixture_name == "__skip__":
        pytest.skip("No fixtures. Run: python tests/record_fixture.py <name>")

    fixture = _load_fixture(fixture_name)
    transcriptions = [w["text"] for w in fixture["windows"] if w["text"]]
    if not transcriptions:
        pytest.skip("Silent recording")

    s = StreamingSession(
        decoder=FakeDecoder(),
        typer=MagicMock(spec=TyperBackend),
        recorder=MagicMock(),
    )
    for text in transcriptions[:-1]:
        s._apply_correction(text)
    s._apply_correction(transcriptions[-1], final=True)

    assert s._display.text == transcriptions[-1]


@pytest.mark.parametrize("fixture_name", _get_fixture_names() or ["__skip__"])
def test_fixture_text_grows(fixture_name):
    """Fixture: typed text grows over time (not stuck)."""
    if fixture_name == "__skip__":
        pytest.skip("No fixtures. Run: python tests/record_fixture.py <name>")

    fixture = _load_fixture(fixture_name)
    transcriptions = [w["text"] for w in fixture["windows"] if w["text"]]
    if len(transcriptions) < 3:
        pytest.skip("Too few transcriptions")

    s = StreamingSession(
        decoder=FakeDecoder(),
        typer=MagicMock(spec=TyperBackend),
        recorder=MagicMock(),
    )
    lengths = []
    for text in transcriptions:
        s._apply_correction(text)
        lengths.append(len(s._display.text))

    # Text should grow at some point (not all zeros after first)
    assert max(lengths) > lengths[0], "Text never grew beyond first transcription"


# --- Preedit path (StreamingTyper) ---

class _MockStreamingTyper:
    """Mock that satisfies StreamingTyper protocol."""
    name = "mock-ibus"

    def probe(self):
        pass

    def type_text(self, text):
        pass

    def delete_chars(self, n):
        pass

    def update_preedit(self, text):
        pass

    def commit_text(self, text):
        pass

    def clear_preedit(self):
        pass


class TestPreeditPath:
    def _make_session(self):
        typer = MagicMock(spec=_MockStreamingTyper)
        typer.name = "mock-ibus"
        # Make isinstance check work
        typer.update_preedit = MagicMock()
        typer.commit_text = MagicMock()
        typer.clear_preedit = MagicMock()
        typer.type_text = MagicMock()
        typer.delete_chars = MagicMock()
        return StreamingSession(
            decoder=FakeDecoder(),
            typer=typer,
            recorder=MagicMock(),
        )

    def test_mock_is_streaming_typer(self):
        typer = _MockStreamingTyper()
        assert isinstance(typer, StreamingTyper)

    def test_initial_uses_preedit(self):
        s = self._make_session()
        s._apply_correction("Hello world")
        s._display.typer.update_preedit.assert_called_once_with("Hello world")
        s._display.typer.type_text.assert_not_called()
        assert s._display.text == "Hello world"

    def test_update_replaces_preedit(self):
        s = self._make_session()
        s._apply_correction("Hello")
        s._apply_correction("Hello world")
        assert s._display.typer.update_preedit.call_count == 2
        s._display.typer.update_preedit.assert_called_with("Hello world")
        assert s._display.text == "Hello world"

    def test_final_commits(self):
        s = self._make_session()
        s._apply_correction("Hello")
        s._apply_correction("Hello world", final=True)
        s._display.typer.commit_text.assert_called_once_with("Hello world")
        assert s._display.text == "Hello world"

    def test_no_deletions_ever(self):
        s = self._make_session()
        for text in ["Hello", "Hello world", "Hello world how", "Different text entirely"]:
            s._apply_correction(text)
        s._display.typer.delete_chars.assert_not_called()

    def test_same_text_skipped(self):
        s = self._make_session()
        s._apply_correction("Hello")
        s._apply_correction("Hello")
        assert s._display.typer.update_preedit.call_count == 1

    def test_whisper_flipflop_trivial(self):
        """Preedit handles Whisper instability trivially - just replace text."""
        s = self._make_session()
        sequence = [
            "Testing, testing.",
            "Testing testing testing hello.",
            "Testing, testing, testing, hello, how are you.",
            "Testing testing testing hello how are you today.",
        ]
        for text in sequence[:-1]:
            s._apply_correction(text)
        s._apply_correction(sequence[-1], final=True)
        assert s._display.text == sequence[-1]
        s._display.typer.delete_chars.assert_not_called()


# --- Output ownership gate (fix #4) ---

class TestOutputOwnershipGate:
    """A superseded session must emit NO typer output on the final path."""

    def _session(self, is_current):
        return StreamingSession(
            decoder=FakeDecoder(),
            typer=MagicMock(spec=TyperBackend),
            recorder=MagicMock(),
            is_current=is_current,
        )

    def test_superseded_final_emits_nothing(self):
        s = self._session(is_current=lambda: False)
        s._display.text = "Hello world"
        s._apply_correction("Hello world corrected", final=True)
        s._display.typer.type_text.assert_not_called()
        s._display.typer.delete_chars.assert_not_called()
        assert s._result == "Hello world corrected"     # for the history
        # A cancel deletes what is on screen, not what was only decoded.
        assert s._display.text == "Hello world"

    def test_current_final_still_emits(self):
        s = self._session(is_current=lambda: True)
        s._display.text = "Hello"
        s._apply_correction("Hello world", final=True)
        # Non-streaming typer: char diff appends " world"
        s._display.typer.type_text.assert_called_once_with(" world")

    def test_superseded_preedit_final_no_commit(self):
        typer = MagicMock(spec=_MockStreamingTyper)
        typer.name = "mock-ibus"
        typer.commit_text = MagicMock()
        typer.update_preedit = MagicMock()
        s = StreamingSession(
            decoder=FakeDecoder(), typer=typer, recorder=MagicMock(),
            is_current=lambda: False,
        )
        s._display.text = "Hello"
        s._apply_correction("Hello world", final=True)
        typer.commit_text.assert_not_called()

    def test_default_is_current_true(self):
        s = StreamingSession(
            decoder=FakeDecoder(),
            typer=MagicMock(spec=TyperBackend),
            recorder=MagicMock(),
        )
        assert s._is_current() is True


# --- Commit interim text on final-pass timeout (fix #9) ---

class TestCommitInterimOnFinal:
    def _streaming_session(self, is_current=lambda: True):
        typer = MagicMock(spec=_MockStreamingTyper)
        typer.name = "mock-ibus"
        typer.commit_text = MagicMock()
        s = StreamingSession(
            decoder=FakeDecoder(), typer=typer, recorder=MagicMock(),
            is_current=is_current,
        )
        return s, typer

    def test_commits_interim_preedit(self):
        s, typer = self._streaming_session()
        s._display.text = "hello there friend"
        s._commit_interim_on_final()
        typer.commit_text.assert_called_once_with("hello there friend")

    def test_no_interim_nothing_committed(self):
        s, typer = self._streaming_session()
        s._display.text = ""
        s._commit_interim_on_final()
        typer.commit_text.assert_not_called()

    def test_superseded_does_not_commit(self):
        s, typer = self._streaming_session(is_current=lambda: False)
        s._display.text = "hello there"
        s._commit_interim_on_final()
        typer.commit_text.assert_not_called()

    def test_final_empty_text_commits_interim(self):
        """Full path: final transcription returns '' (timeout) but interim
        preedit exists -> it's committed, not dropped."""
        transcriber = FakeDecoder()
        transcriber.transcribe.return_value = ""  # simulate timeout / empty
        transcriber.last_segments = []
        typer = MagicMock(spec=_MockStreamingTyper)
        typer.name = "mock-ibus"
        typer.commit_text = MagicMock()
        recorder = MagicMock()
        recorder.sample_rate = 16000
        s = StreamingSession(transcriber, typer, recorder, is_current=lambda: True)
        s._display.text = "interim words here"
        s._final_audio = np.ones(16000, dtype=np.float32)
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        typer.commit_text.assert_called_once_with("interim words here")


# --- Mid-session typer swap (fix #1 fallback) ---

class TestSetTyper:
    def test_swap_resets_typed_text(self):
        s = StreamingSession(
            decoder=FakeDecoder(),
            typer=MagicMock(spec=TyperBackend),
            recorder=MagicMock(),
        )
        s._display.text = "stranded preedit"
        new_typer = MagicMock(spec=TyperBackend)
        s.set_typer(new_typer)
        assert s._display.typer is new_typer
        assert s._display.text == ""


# --- Worker loop integration ---

class TestWorkerLoop:
    @staticmethod
    def _track_waiting(session: StreamingSession) -> threading.Event:
        waiting = threading.Event()
        orig_wait = session._pending.wait

        def tracked_wait(timeout=None):
            waiting.set()
            return orig_wait(timeout=timeout)

        session._pending.wait = tracked_wait
        return waiting

    def test_fires_on_event(self):
        transcriber = FakeDecoder()
        transcriber.transcribe.return_value = "Hello"
        typed = threading.Event()
        typer = MagicMock(spec=TyperBackend)
        typer.type_text.side_effect = lambda _: typed.set()
        recorder = MagicMock()
        recorder.sample_rate = 16000
        recorder.get_audio_so_far.return_value = np.zeros(32000, dtype=np.float32)

        session = StreamingSession(transcriber, typer, recorder)
        waiting = self._track_waiting(session)
        session._worker_thread = threading.Thread(
            target=session._worker_loop, daemon=True,
        )
        session._worker_thread.start()

        assert waiting.wait(timeout=2)
        session._pending.set()
        deadline = time.monotonic() + 2     # the second draft agrees: typed
        while not typed.is_set() and time.monotonic() < deadline:
            session._last_decode_end = 0    # as if new audio had come
            session._pending.set()
            typed.wait(timeout=0.02)
        assert typed.is_set()

        session._stop_event.set()
        session._pending.set()
        session._worker_thread.join(timeout=5)

        transcriber.transcribe.assert_called()
        typer.type_text.assert_called_with("Hello")

    def test_stop_does_final_transcription(self):
        transcriber = FakeDecoder()
        transcriber.transcribe.return_value = "Final text"
        typer = MagicMock(spec=TyperBackend)
        recorder = MagicMock()
        recorder.sample_rate = 16000
        recorder.get_audio_so_far.return_value = np.zeros(16000, dtype=np.float32)
        recorder.set_on_speech_pause = MagicMock()

        session = StreamingSession(transcriber, typer, recorder)
        session._worker_thread = threading.Thread(
            target=session._worker_loop, daemon=True,
        )
        session._worker_thread.start()

        result = session.stop()
        assert result == "Final text"

    def test_vad_pauses_collapse(self):
        call_count = 0
        first_started = threading.Event()
        release_first = threading.Event()
        transcriber = FakeDecoder()

        def slow_transcribe(audio, final=False, context=None):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                first_started.set()
                release_first.wait(timeout=2)
            return f"text {call_count}"

        transcriber.transcribe.side_effect = slow_transcribe
        typer = MagicMock(spec=TyperBackend)
        recorder = MagicMock()
        recorder.sample_rate = 16000
        recorder.get_audio_so_far.return_value = np.zeros(32000, dtype=np.float32)
        recorder.set_on_speech_pause = MagicMock()

        session = StreamingSession(transcriber, typer, recorder)
        waiting = self._track_waiting(session)
        session._worker_thread = threading.Thread(
            target=session._worker_loop, daemon=True,
        )
        session._worker_thread.start()

        assert waiting.wait(timeout=2)
        session._pending.set()
        assert first_started.wait(timeout=2)
        waiting.clear()
        for _ in range(5):
            session._pending.set()
        release_first.set()
        assert waiting.wait(timeout=2)

        session._stop_event.set()
        session._pending.set()
        session._worker_thread.join(timeout=5)

        assert 1 <= transcriber.transcribe.call_count < 5


# --- on_interim callback ---

class TestOnInterim:
    def _make_session(self, cb):
        recorder = MagicMock()
        recorder.sample_rate = 16000
        transcriber = FakeDecoder()
        session = StreamingSession(
            decoder=transcriber,
            typer=MagicMock(spec=TyperBackend),
            recorder=recorder,
            on_interim=cb,
        )
        recorder.get_audio_so_far.return_value = np.zeros(16000 * 2, dtype=np.float32)
        return session, transcriber

    def test_fires_on_new_text(self):
        calls = []
        s, tr = self._make_session(calls.append)
        tr.transcribe.return_value = "Hello world"
        s._transcribe_and_apply()
        assert calls == ["Hello world"]

    def test_no_fire_when_text_unchanged(self):
        calls = []
        s, tr = self._make_session(calls.append)
        tr.transcribe.return_value = "Hello world"
        s._transcribe_and_apply()
        s._transcribe_and_apply()
        assert calls == ["Hello world"]

    def test_no_fire_on_final(self):
        calls = []
        s, tr = self._make_session(calls.append)
        tr.transcribe.return_value = "Hello world"
        s._final_audio = np.zeros(16000 * 2, dtype=np.float32)
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        assert calls == []
        assert s.interim_text == "Hello world"

    def test_callback_error_is_swallowed(self):
        def boom(_text):
            raise RuntimeError("clipboard exploded")
        s, tr = self._make_session(boom)
        tr.transcribe.return_value = "Hello world"
        s._transcribe_and_apply()  # must not raise
        assert s.interim_text == "Hello world"

    def test_interim_text_property(self):
        s, _ = self._make_session(None)
        s._apply_correction("Hello world")
        assert s.interim_text == "Hello world"

    def test_fires_with_the_decoded_text_when_the_typer_skips_it(self):
        """A keystroke typer holds words back; the bubble must still show
        what was heard."""
        calls = []
        s, tr = self._make_session(calls.append)
        tr.transcribe.return_value = "Hello there world"
        s._transcribe_and_apply()
        s._recorder.get_audio_so_far.return_value = np.zeros(16000 * 4, dtype=np.float32)
        tr.transcribe.return_value = "Hullo there world and more"
        s._transcribe_and_apply()
        assert s._display.text == "Hello there"        # the typer kept the old words
        assert s.interim_text == "Hullo there world and more"
        assert calls == ["Hello there world", "Hullo there world and more"]


# --- incremental finalization (segment freezing) ---

SR = 16000


def _silent(secs):
    return np.zeros(int(SR * secs), dtype=np.float32)


def _loud(secs):
    return np.full(int(SR * secs), 0.5, dtype=np.float32)


class TestSegmentFreeze:
    def _make_session(self, freeze_secs=2.0):
        recorder = MagicMock()
        recorder.sample_rate = SR
        transcriber = FakeDecoder()
        transcriber.last_segments = []
        session = StreamingSession(
            decoder=transcriber,
            typer=MagicMock(spec=TyperBackend),
            recorder=recorder,
            freeze_secs=freeze_secs,
        )
        return session, transcriber, recorder

    def test_freeze_cuts_at_interior_pause(self):
        s, tr, rec = self._make_session(freeze_secs=2.0)
        # 2.5s speech, 0.5s pause, 2s speech: cut must land in the pause
        rec.get_audio_so_far.return_value = np.concatenate(
            [_loud(2.5), _silent(0.5), _loud(2.0)])
        s._shown_samples = SR * 4   # by the interim before
        tr.transcribe.return_value = "hello there friend"
        s._transcribe_and_apply()
        assert s._frozen_raw == "hello there friend"
        # Boundary inside the pause (2.5s..3.0s), NOT at the end of audio
        assert SR * 2.5 <= s._frozen_samples <= SR * 3.0
        # Freeze pass gets beam search and decodes ONLY the chunk
        assert tr.transcribe.call_args.kwargs["final"] is True
        assert len(tr.transcribe.call_args.args[0]) == s._frozen_samples
        # Display untouched: interim text already covers this audio
        s._display.typer.type_text.assert_not_called()

    def test_pause_freezes_tail_up_to_the_reported_pause(self):
        from voiceio.streaming import _PAUSE_CUT_BACKOFF_SECS
        s, tr, rec = self._make_session(freeze_secs=8.0)
        audio = np.concatenate([_loud(4.5), _silent(0.7)])
        rec.get_audio_so_far.return_value = audio
        s._on_vad_pause()           # the recorder's VAD heard a pause here
        rec.get_audio_so_far.return_value = np.concatenate([audio, _loud(0.5)])
        s._shown_samples = len(audio)   # by the interim before
        tr.transcribe.return_value = "hello there friend"
        s._transcribe_and_apply()
        # Frozen long before freeze_secs, cut inside the pause
        assert s._frozen_samples == len(audio) - int(_PAUSE_CUT_BACKOFF_SECS * SR)
        assert s._frozen_raw == "hello there friend"
        assert tr.transcribe.call_args.kwargs["final"] is True
        assert len(tr.transcribe.call_args.args[0]) == s._frozen_samples
        assert s.trace[-1]["cut"] == "pause"
        s._display.typer.type_text.assert_not_called()

    def test_pause_freeze_ignores_backpressure(self):
        s, tr, rec = self._make_session(freeze_secs=8.0)
        audio = np.concatenate([_loud(4.5), _silent(0.7)])
        rec.get_audio_so_far.return_value = audio
        s._last_decode_end = len(audio)   # an interim just covered all of it
        s._last_decode_secs = 5.0
        s._on_vad_pause()
        tr.transcribe.return_value = "hello there friend"
        s._transcribe_and_apply()
        assert s._frozen_raw == "hello there friend"

    @pytest.mark.parametrize("vad", [True, False])
    def test_pause_after_too_little_speech_is_not_frozen(self, vad):
        from voiceio.audio_source import SpeechSpans
        from voiceio.streaming import _PAUSE_FREEZE_MIN_SECS
        s, tr, rec = self._make_session(freeze_secs=8.0)
        rec.speech_spans.return_value = SpeechSpans() if vad else None
        rec.get_audio_so_far.return_value = np.concatenate(
            [_loud(_PAUSE_FREEZE_MIN_SECS - 1), _silent(0.7)])
        s._on_vad_pause()
        tr.transcribe.return_value = "hello"
        s._transcribe_and_apply()
        assert s._frozen_samples == 0
        # Shown as an interim, decoded as the final would be (_settle). Without
        # a VAD (the server) stop() could not reuse that decode: a draft does.
        assert tr.transcribe.call_args.kwargs["final"] is vad
        assert s._pause_at is None   # consumed: a later pause is judged afresh

    def test_no_pause_freeze_when_freezing_disabled(self):
        s, tr, rec = self._make_session(freeze_secs=0)
        rec.get_audio_so_far.return_value = np.concatenate([_loud(6), _silent(0.7)])
        s._on_vad_pause()
        tr.transcribe.return_value = "hello there friend"
        s._transcribe_and_apply()
        assert s._frozen_samples == 0

    def test_stop_after_pause_freeze_decodes_only_the_rest(self):
        s, tr, rec = self._make_session(freeze_secs=8.0)
        audio = np.concatenate([_loud(4.5), _silent(0.7)])
        rec.get_audio_so_far.return_value = audio
        s._on_vad_pause()
        tr.transcribe.return_value = "hello there friend"
        s._transcribe_and_apply()
        final_audio = np.concatenate([audio, _loud(1.0)])
        tr.transcribe.return_value = "bye"
        s.stop(final_audio)
        assert len(tr.transcribe.call_args.args[0]) == len(final_audio) - s._frozen_samples
        assert s.raw_final_text == "hello there friend bye"

    def test_no_freeze_when_tail_is_speech(self):
        s, tr, rec = self._make_session(freeze_secs=2.0)
        rec.get_audio_so_far.return_value = _loud(3)
        tr.transcribe.return_value = "hello there friend"
        s._transcribe_and_apply()
        assert s._frozen_raw == ""
        assert s._frozen_samples == 0
        assert tr.transcribe.call_args.kwargs["final"] is False

    def test_no_freeze_when_disabled(self):
        s, tr, rec = self._make_session(freeze_secs=0)
        rec.get_audio_so_far.return_value = _silent(30)
        tr.transcribe.return_value = "hello there friend"
        s._transcribe_and_apply()
        assert s._frozen_raw == ""

    def test_interim_after_freeze_decodes_only_tail(self):
        s, tr, rec = self._make_session(freeze_secs=2.0)
        s._frozen_raw = "hello there friend"
        s._frozen_samples = SR * 3
        rec.get_audio_so_far.return_value = np.concatenate([_silent(3), _loud(1.5)])
        tr.transcribe.return_value = "how are"
        s._transcribe_and_apply()
        sent_audio = tr.transcribe.call_args.args[0]
        assert len(sent_audio) == SR * 1.5  # only the un-frozen tail
        assert "hello there friend" in tr.transcribe.call_args.kwargs["context"]
        assert s.interim_text == "hello there friend how are"

    def test_final_decodes_only_tail_and_merges(self):
        s, tr, rec = self._make_session(freeze_secs=2.0)
        s._frozen_raw = "hello there friend"
        s._frozen_samples = SR * 3
        s._final_audio = np.concatenate([_silent(3), _loud(2)])
        tr.transcribe.return_value = "how are you"
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        sent_audio = tr.transcribe.call_args.args[0]
        assert len(sent_audio) == SR * 2
        assert s.raw_final_text == "hello there friend how are you"
        assert s.final_latency["frozen_secs"] == 3.0
        assert s.final_latency["tail_secs"] == 2.0
        assert s._display.text == "hello there friend how are you"

    def test_final_with_silent_tail_commits_frozen_text(self):
        s, tr, rec = self._make_session(freeze_secs=2.0)
        s._frozen_raw = "hello there friend"
        s._frozen_samples = SR * 3
        # Tiny trailing tail is still decoded (a clipped last word must not
        # be dropped); here it is genuinely silent, so frozen text commits.
        s._final_audio = np.concatenate([_silent(3), _silent(0.1)])
        tr.transcribe.return_value = ""
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        tr.transcribe.assert_called_once()
        assert s.raw_final_text == "hello there friend"
        assert s._display.text == "hello there friend"

    def test_frozen_segments_accumulate_into_final(self):
        s, tr, rec = self._make_session(freeze_secs=2.0)
        rec.get_audio_so_far.return_value = _silent(3)
        tr.transcribe.return_value = "hello there friend"
        tr.last_segments = [{"text": "hello there friend", "avg_logprob": -0.2}]
        s._transcribe_and_apply()  # freeze pass
        s._final_audio = np.concatenate([_silent(3), _loud(2)])
        tr.transcribe.return_value = "how are you"
        tr.last_segments = [{"text": "how are you", "avg_logprob": -0.3}]
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        assert [seg["text"] for seg in s.final_segments] == [
            "hello there friend", "how are you",
        ]

    def test_abort_discards_frozen_text(self):
        s, tr, rec = self._make_session(freeze_secs=2.0)
        s._frozen_raw = "hello there friend"
        s._frozen_samples = SR * 3
        s._display.text = "hello there friend"
        rec.get_audio_so_far.return_value = np.concatenate([_silent(3), _loud(1.5)])
        tr.transcribe.return_value = "scratch that"
        from voiceio.commands import CommandProcessor
        from voiceio.core.pipeline import Commands, Pipeline
        s._pipeline = Pipeline([Commands(CommandProcessor(editing=True))])
        s._transcribe_and_apply()
        assert s._frozen_raw == ""
        assert s._display.text == ""
        # Frozen boundary advances so the wiped audio is never re-decoded
        assert s._frozen_samples == SR * 4.5


class TestDecodeTrace:
    def test_trace_records_pass_kinds(self):
        recorder = MagicMock()
        recorder.sample_rate = SR
        transcriber = FakeDecoder()
        transcriber.last_segments = []
        s = StreamingSession(
            decoder=transcriber,
            typer=MagicMock(spec=TyperBackend),
            recorder=recorder,
            freeze_secs=2.0,
        )
        transcriber.transcribe.return_value = "hello there friend"
        recorder.get_audio_so_far.return_value = _silent(3)
        s._transcribe_and_apply()  # freeze pass (interior cut in silence)
        s._final_audio = np.concatenate([_silent(3), _loud(1)])
        transcriber.transcribe.return_value = "bye"
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        kinds = [p["kind"] for p in s.trace]
        assert kinds == ["freeze", "final"]
        assert s.trace[0]["text"] == "hello there friend"
        assert s.trace[1]["tail_secs"] > 0
        assert all("secs" in p for p in s.trace)


# --- code-review regressions: decode failures must never lose audio/text ---

class TestDecodeFailureSafety:
    def _make_session(self, freeze_secs=2.0, typer_spec=TyperBackend):
        recorder = MagicMock()
        recorder.sample_rate = SR
        transcriber = FakeDecoder()
        transcriber.last_segments = []
        s = StreamingSession(
            decoder=transcriber,
            typer=MagicMock(spec=typer_spec),
            recorder=recorder,
            freeze_secs=freeze_secs,
        )
        return s, transcriber, recorder

    def test_failed_freeze_decode_does_not_advance_boundary(self):
        s, tr, rec = self._make_session()
        rec.get_audio_so_far.return_value = _silent(3)
        tr.transcribe.side_effect = RuntimeError("decode timed out")
        s._transcribe_and_apply()
        assert s._frozen_samples == 0  # audio NOT discarded
        assert s._frozen_raw == ""

    def test_failed_final_decode_commits_interim_text(self):
        s, tr, rec = self._make_session(typer_spec=StreamingTyper)
        s._frozen_raw = "hello there friend"
        s._frozen_samples = SR * 3
        s._display.text = "hello there friend how are you"  # shown via preedit
        s._final_audio = np.concatenate([_silent(3), _loud(2)])
        tr.transcribe.side_effect = RuntimeError("decode timed out")
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        # Interim text committed, not char-diffed down to frozen-only text
        s._display.typer.commit_text.assert_called_once_with("hello there friend how are you")
        assert s.final_latency.get("decode_failed") is True

    def test_final_decodes_sub_300ms_tail(self):
        s, tr, rec = self._make_session()
        s._frozen_raw = "hello there friend"
        s._frozen_samples = SR * 3
        s._final_audio = np.concatenate([_silent(3), _loud(0.25)])
        tr.transcribe.return_value = "yes"
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        tr.transcribe.assert_called_once()  # short last word not dropped
        assert s.raw_final_text == "hello there friend yes"

    def test_empty_interim_decode_keeps_display(self):
        s, tr, rec = self._make_session(freeze_secs=0)
        s._frozen_raw = "hello there friend"
        s._frozen_samples = SR * 3
        s._display.text = "hello there friend how are"
        rec.get_audio_so_far.return_value = np.concatenate([_silent(3), _loud(1.5)])
        tr.transcribe.return_value = ""  # transient decoder flake
        s._transcribe_and_apply()
        s._display.typer.type_text.assert_not_called()
        s._display.typer.delete_chars.assert_not_called()
        assert s._display.text == "hello there friend how are"

    def test_quiet_mic_speech_finds_no_cut(self):
        from voiceio.streaming import _find_freeze_cut
        # Continuous speech on a low-gain mic: quiet in absolute terms but
        # uniform — no window is quiet relative to the tail, so no cut.
        quiet_speech = np.full(SR * 3, 0.005, dtype=np.float32)
        assert _find_freeze_cut(quiet_speech, SR, 2.0) is None
        # Same quiet mic with a real pause after the threshold IS cuttable.
        with_pause = np.concatenate([
            np.full(int(SR * 2.2), 0.005, dtype=np.float32), _silent(0.5),
            np.full(int(SR * 0.3), 0.005, dtype=np.float32),
        ])
        cut = _find_freeze_cut(with_pause, SR, 2.0)
        assert cut is not None and SR * 2.2 <= cut <= SR * 2.8


class TestFreezeCalibration:
    def test_hot_noise_floor_pause_is_cuttable(self):
        """Real-mic calibration: noise floor ~0.3x of tail RMS IS a pause."""
        from voiceio.streaming import _find_freeze_cut
        speech = np.full(int(SR * 2.5), 0.12, dtype=np.float32)
        pause = np.full(int(SR * 0.5), 0.03, dtype=np.float32)  # noise floor
        cut = _find_freeze_cut(np.concatenate([speech, pause]), SR, 2.0)
        assert cut is not None and cut >= SR * 2.3

    def test_speech_level_tail_has_no_cut(self):
        from voiceio.streaming import _find_freeze_cut
        tail = np.full(SR * 3, 0.12, dtype=np.float32)
        assert _find_freeze_cut(tail, SR, 2.0) is None


class TestDecodeBackpressure:
    def _make_session(self):
        recorder = MagicMock()
        recorder.sample_rate = SR
        transcriber = FakeDecoder()
        transcriber.last_segments = []
        s = StreamingSession(
            decoder=transcriber,
            typer=MagicMock(spec=TyperBackend),
            recorder=recorder,
        )
        return s, transcriber, recorder

    def test_interim_skipped_while_behind(self):
        """No new interim until new audio >= duration of the last decode."""
        s, tr, rec = self._make_session()
        s._last_decode_end = SR * 10
        s._last_decode_secs = 8.0  # last decode took 8s (contended CPU)
        rec.get_audio_so_far.return_value = _loud(13)  # only 3s new audio
        s._transcribe_and_apply()
        tr.transcribe.assert_not_called()

    def test_interim_runs_once_caught_up(self):
        s, tr, rec = self._make_session()
        s._last_decode_end = SR * 10
        s._last_decode_secs = 8.0
        rec.get_audio_so_far.return_value = _loud(19)  # 9s new audio > 8s
        tr.transcribe.return_value = "hello"
        s._transcribe_and_apply()
        tr.transcribe.assert_called_once()
        assert s._last_decode_end == SR * 19

    def test_final_never_skipped_by_backpressure(self):
        s, tr, rec = self._make_session()
        s._last_decode_end = SR * 10
        s._last_decode_secs = 60.0
        s._final_audio = _loud(11)
        tr.transcribe.return_value = "hello"
        s._transcribe_and_apply(min_seconds=0.5, final=True)
        tr.transcribe.assert_called_once()


class TestStaleInterimAfterStop:
    def test_interim_completing_after_stop_is_discarded(self):
        """A slow interim decode finishing post-stop must not touch the display."""
        recorder = MagicMock()
        recorder.sample_rate = SR
        transcriber = FakeDecoder()
        transcriber.last_segments = []
        s = StreamingSession(
            decoder=transcriber,
            typer=MagicMock(spec=StreamingTyper),
            recorder=recorder,
        )
        s._display.text = "Okay."
        recorder.get_audio_so_far.return_value = _loud(8)

        def slow_then_stopped(audio, final=False, context=None):
            s._stop_event.set()  # stop pressed while decode in flight
            return "Okay, two things. One, is it"

        transcriber.transcribe.side_effect = slow_then_stopped
        s._transcribe_and_apply()
        s._display.typer.update_preedit.assert_not_called()
        assert s._display.text == "Okay."  # display state untouched


class TestStopDoesNotWaitForInterim:
    """With a dedicated final lane, pressing stop must not queue behind the
    interim preview that happens to be decoding (measured p90 10s of waiting)."""

    def test_final_runs_while_interim_still_decoding(self):
        from voiceio.core.decoders.lanes import DualLane
        interim_started = threading.Event()
        release_interim = threading.Event()

        draft = FakeDecoder()

        def slow_interim(audio, final=False, context=None):
            interim_started.set()
            release_interim.wait(10)
            return "stale interim"

        draft.transcribe.side_effect = slow_interim
        final_lane = FakeDecoder()
        final_lane.transcribe.return_value = "final words"

        typer = MagicMock(spec=TyperBackend)
        recorder = MagicMock()
        recorder.sample_rate = SR
        recorder.get_audio_so_far.return_value = _loud(2)
        session = StreamingSession(DualLane(draft, final_lane), typer, recorder)
        session.start()
        session._pending.set()
        assert interim_started.wait(5)

        t0 = time.monotonic()
        text = session.stop(_loud(2))
        elapsed = time.monotonic() - t0
        release_interim.set()

        assert text == "final words"
        assert elapsed < 1.0, f"stop waited {elapsed:.1f}s on the interim"
        typer.type_text.assert_called_with("final words")

    def test_abandoned_interim_never_types_after_final(self):
        from voiceio.core.decoders.lanes import DualLane
        release_interim = threading.Event()
        started = threading.Event()
        draft = FakeDecoder()

        def slow_interim(audio, final=False, context=None):
            started.set()
            release_interim.wait(10)
            return "stale interim text"

        draft.transcribe.side_effect = slow_interim
        final_lane = FakeDecoder()
        final_lane.transcribe.return_value = "final words"
        typer = MagicMock(spec=TyperBackend)
        recorder = MagicMock()
        recorder.sample_rate = SR
        recorder.get_audio_so_far.return_value = _loud(2)
        session = StreamingSession(DualLane(draft, final_lane), typer, recorder)
        session.start()
        session._pending.set()
        assert started.wait(5)
        session.stop(_loud(2))
        release_interim.set()
        session._worker_thread.join(5)
        typed = [c.args[0] for c in typer.type_text.call_args_list]
        assert "stale interim text" not in " ".join(typed)


def test_freeze_cut_forced_when_no_pause_in_search_span():
    from voiceio.streaming import _FREEZE_SEARCH_SECS, _find_freeze_cut
    rng = np.random.default_rng(0)
    speech = (rng.standard_normal(int(SR * (2 + _FREEZE_SEARCH_SECS + 1))) * 0.3).astype(np.float32)
    assert _find_freeze_cut(speech, SR, 2.0) is None
    cut = _find_freeze_cut(speech, SR, 2.0, force=True)
    assert cut is not None and SR * 2 <= cut <= SR * (2 + _FREEZE_SEARCH_SECS)


def test_stop_decodes_tail_in_parallel_with_inflight_freeze():
    """With two lanes, stop must not serialize behind a freeze decode: the
    audio past the freeze cut is decoded on the draft lane meanwhile."""
    from voiceio.core.decoders.lanes import DualLane
    freeze_started = threading.Event()
    release_freeze = threading.Event()
    final_lane, draft = FakeDecoder(), FakeDecoder()
    calls = []

    def final_side(audio, final=False, context=None):
        calls.append(("final", len(audio)))
        freeze_started.set()
        release_freeze.wait(10)
        return "frozen part"

    final_lane.transcribe.side_effect = final_side
    draft.transcribe.side_effect = lambda audio, final=False, context=None: (
        calls.append(("draft", final)) or ("tail part" if final else "interim"))
    recorder = MagicMock()
    recorder.sample_rate = SR
    audio = np.concatenate([_loud(2), _silent(1), _loud(1)])
    recorder.get_audio_so_far.return_value = audio
    s = StreamingSession(DualLane(draft, final_lane), MagicMock(spec=TyperBackend),
                         recorder, freeze_secs=2.0)
    s._last_decode_secs = 0.0
    t = threading.Thread(target=s._transcribe_and_apply, daemon=True)
    t.start()                       # freeze pass blocks on the final lane
    assert freeze_started.wait(5)
    stopper = threading.Thread(target=lambda: calls.append(("result", s.stop(audio))))
    stopper.start()
    for _ in range(100):            # draft tail decode happens while frozen
        if ("draft", True) in calls:
            break
        time.sleep(0.02)
    assert ("draft", True) in calls
    release_freeze.set()
    stopper.join(5)
    assert ("result", "frozen part tail part") in calls



# ── a freeze cut is not a sentence end ───────────────────────────────────

@pytest.mark.parametrize("left, right, across, joined", [
    # The reported dictation: the pause cut after "as" made a sentence end.
    ("Here it is. I'm writing as.", "I speak.", "I'm writing as I speak.",
     "Here it is. I'm writing as I speak."),
    # The window has a comma there and the next word in lower case.
    ("then it will be used.", "The new image set.", "be used, the new image",
     "then it will be used, the new image set."),
    # The same for a question or an exclamation the cut made.
    ("So, you think that?", "Now it will work better?",
     "you think that now it will work", "So, you think that now it will work better?"),
    ("Wow, look at that!", "It is big.", "look at that, it is big",
     "Wow, look at that, it is big."),
    # A real question or exclamation stays.
    ("Is it ready?", "Yes it is.", "Is it ready? Yes it is", "Is it ready? Yes it is."),
    ("Wow!", "It works.", "Wow! It works.", "Wow! It works."),
    # A real sentence end stays.
    ("It works.", "Next we test it.", "It works. Next we",
     "It works. Next we test it."),
    # Words the window does not have: joined as decoded.
    ("It works.", "Next we test it.", "it worked next", "It works. Next we test it."),
    ("Is it?", "Yes.", "is it so", "Is it? Yes."),
    ("", "Yes.", "yes", "Yes."),
    ("It works.", "", "it works", "It works."),
])
def test_join_at_cut(left, right, across, joined):
    from voiceio.streaming import _join_at_cut
    assert _join_at_cut(left, right, across) == joined


def _parakeet_like(audio, final=False, context=None) -> str:
    """Reads 0.5 s words back like Parakeet: no prompt, a capital and a period
    at each sentence, which ends at a second of quiet or at the end of the
    audio, a cut included."""
    from test_silent_tail import BLOCK
    text, last_loud, prev = "", None, None
    for i in range(0, len(audio), BLOCK):
        v = float(np.mean(audio[i:i + BLOCK]))
        if abs(v) <= 0.05:
            continue
        word = f"w{round(v * 100)}"
        gap = None if last_loud is None else i // BLOCK - last_loud
        if gap is None:
            text = word.capitalize()
        elif gap > 10:
            text += ". " + word.capitalize()
        elif word != prev or gap > 1:
            text += " " + word
        last_loud, prev = i // BLOCK, word
    return text + "." if text else ""


@pytest.mark.parametrize("pause, joined", [
    (0.8, "W20 w21 w22 w23 w24 w25 w26 w27 w28 w29 w40 w41."),
    (1.5, "W20 w21 w22 w23 w24 w25 w26 w27 w28 w29. W40 w41."),
])
def test_pause_freeze_of_a_promptless_decoder_keeps_the_sentence(pause, joined):
    from test_silent_tail import TEN, _feed, _quiet, _rig, _stop, _words

    from voiceio.core.decoders.base import BiasMode, Capabilities
    dec = FakeDecoder()
    dec.name = "sherpa:parakeet-tdt-0.6b-v2"
    dec.capabilities = Capabilities(bias=BiasMode.HOTWORDS | BiasMode.UNBOUNDED)
    dec.transcribe.side_effect = _parakeet_like
    rec, s, _ = _rig(decoder=dec)
    _feed(rec, _words(*TEN), session=s)
    _feed(rec, _quiet(pause), session=s)
    assert s._frozen_samples                         # the pause froze the sentence
    _feed(rec, np.concatenate([_words(40, 41), _quiet(0.3)]), session=s)
    _stop(rec, s)
    assert s.raw_final_text == joined


def test_a_decoder_with_a_prompt_joins_as_decoded():
    """Whisper continues the sentence from the frozen text it is prompted
    with: no window decode."""
    from voiceio.streaming import StreamingSession
    dec = FakeDecoder()
    dec.transcribe.return_value = "I speak."
    session = StreamingSession(dec, MagicMock(spec=TyperBackend), MagicMock())
    session._frozen_raw = "I'm writing as."
    audio = np.zeros(16000, np.float32)
    assert session._join(audio, 8000, session._frozen_raw, "I speak.", True) \
        == "I'm writing as. I speak."
    dec.transcribe.assert_not_called()


def test_a_whisper_decoder_without_a_prompt_joins_as_decoded():
    """distil-* Whisper models have no PROMPT capability, but they are not
    Parakeet: no window decode."""
    from voiceio.core.decoders.base import BiasMode, Capabilities
    from voiceio.streaming import StreamingSession
    dec = FakeDecoder()
    dec.name = "distil-large-v3"
    dec.capabilities = Capabilities(bias=BiasMode.HOTWORDS)
    session = StreamingSession(dec, MagicMock(spec=TyperBackend), MagicMock())
    audio = np.zeros(16000, np.float32)
    assert session._join(audio, 8000, "I'm writing as.", "I speak.", True) \
        == "I'm writing as. I speak."
    dec.transcribe.assert_not_called()


# ── the decode across a cut never makes stop wait twice ──────────────────

def _parakeet_rig():
    from test_silent_tail import _rig
    dec = FakeDecoder()
    dec.name = "sherpa:parakeet-tdt-0.6b-v2"
    dec.transcribe.side_effect = _parakeet_like
    return _rig(decoder=dec)


def _frozen_then(rec, session, *words):
    """Five seconds of speech frozen at a pause, then `words` (0.5 s each)."""
    from test_silent_tail import TEN, _feed, _quiet, _words
    _feed(rec, _words(*TEN), session=session)
    _feed(rec, _quiet(0.8), session=session)
    assert session._frozen_samples
    _feed(rec, _words(*words))


def test_the_window_around_a_cut_is_decoded_while_recording():
    from test_silent_tail import _stop
    rec, s, dec = _parakeet_rig()
    _frozen_then(rec, s, *range(40, 48))        # 4 s: the whole window is there
    s._prepare_join()
    cut = s._frozen_samples
    window = [len(c.args[0]) for c in dec.transcribe.call_args_list][-1]
    assert window == 6 * 16000 and s._across[cut].done.is_set()
    before = dec.transcribe.call_count
    s._prepare_join()                           # once per cut
    _stop(rec, s)
    assert dec.transcribe.call_count == before + 1      # the tail, nothing else
    assert s.raw_final_text.startswith("W20 w21") and " w29 w40 " in s.raw_final_text


def test_the_window_waits_until_all_of_it_is_recorded():
    rec, s, dec = _parakeet_rig()
    _frozen_then(rec, s, 40, 41)
    before = dec.transcribe.call_count
    s._prepare_join()
    assert dec.transcribe.call_count == before and not s._across


def test_stop_soon_after_a_cut_decodes_window_and_tail_side_by_side():
    from test_silent_tail import _stop
    rec, s, dec = _parakeet_rig()
    _frozen_then(rec, s, 40, 41)
    both = threading.Barrier(2, timeout=5)      # breaks if one waits for the other

    def decode(audio, final=False, context=None):
        both.wait()
        return _parakeet_like(audio)
    dec.transcribe.side_effect = decode
    _stop(rec, s)
    assert s.raw_final_text == "W20 w21 w22 w23 w24 w25 w26 w27 w28 w29 w40 w41."


def test_a_failed_window_decode_joins_as_decoded():
    from test_silent_tail import _stop
    rec, s, dec = _parakeet_rig()
    _frozen_then(rec, s, *range(40, 48))
    dec.transcribe.side_effect = RuntimeError("no")
    s._prepare_join()
    dec.transcribe.side_effect = _parakeet_like
    _stop(rec, s)
    assert " w29. W40 " in s.raw_final_text


def test_whisper_decodes_no_window():
    from test_silent_tail import _rig
    rec, s, dec = _rig()
    _frozen_then(rec, s, *range(40, 48))
    before = dec.transcribe.call_count
    s._prepare_join()
    assert dec.transcribe.call_count == before


# ── what a keystroke typer types while the user speaks ───────────────────

class _Field:
    name = "keys"

    def __init__(self):
        self.text, self.deleted = "", []

    def probe(self):
        return MagicMock(ok=True)

    def type_text(self, text):
        self.text += text

    def delete_chars(self, n):
        self.deleted.append(n)
        self.text = self.text[:-n]


def _typed(drafts, final=None, focus="window"):
    from voiceio.display import TypedText
    field = _Field()
    display = TypedText(field, focus_probe=lambda: focus)
    for draft in drafts:
        display.apply(draft)
    if final is not None:
        display.apply(final, final=True)
    return field


GUESSES = ["It was the manner of light.", "It was the manner of life. I saw the ship.",
           "It was the manner of life. I saw the sheep, not", ]


def test_a_draft_s_last_word_is_a_guess_and_is_not_typed():
    field = _typed(GUESSES)
    assert field.text == "It was the manner of life. I saw the"
    assert field.deleted == []


def test_stop_then_types_only_what_is_missing():
    field = _typed(GUESSES, final="It was the manner of life. I saw the sheep.")
    assert field.text == "It was the manner of life. I saw the sheep." and field.deleted == []


def test_a_word_that_changes_later_is_corrected_while_speaking():
    before, after = "They were a good many sheep here", "There were a good many sheep here and"
    field = _typed([before, before, after, after])
    assert field.text == after and sum(field.deleted) == len(before) - len("The")


def test_a_change_far_back_is_left_to_the_final_pass():
    from voiceio.display import MAX_DRAFT_DELETE
    rest = " word" * (MAX_DRAFT_DELETE // 5)
    field = _typed(["They" + rest] * 2 + ["There" + rest + " more"] * 2)
    assert field.text == "They" + rest and field.deleted == []


def test_nothing_is_deleted_while_speaking_where_focus_is_unknown():
    before, after = "They were a good many sheep here", "There were a good many sheep here and"
    field = _typed([before, before, after, after], focus=None)
    assert field.text == before and field.deleted == []


def test_a_draft_never_types_a_line_break():
    text = "Dear all\n\nthe build is green"
    field = _typed([text] * 3)
    assert field.text == "Dear all"
    assert _typed([text] * 3, final=text).text == text


def test_words_held_back_are_typed_when_the_final_decode_fails():
    from voiceio.display import TypedText
    field = _Field()
    display = TypedText(field, focus_probe=lambda: "window")
    display.apply("hello there friend")
    assert field.text == "hello there"
    display.commit_preview()
    assert field.text == "hello there friend"


# ── corrections, focus and failures (review of 1.32.0) ───────────────────

class _Windows(_Field):
    """Two windows; the user is in `focus`."""

    def __init__(self):
        super().__init__()
        self.windows, self.focus = {"A": "", "B": "x" * 300}, "A"

    def type_text(self, text):
        self.windows[self.focus] += text

    def delete_chars(self, n):
        self.deleted.append(n)
        self.windows[self.focus] = self.windows[self.focus][:-n]


def _twice(display, *drafts):
    for draft in drafts:
        display.apply(draft)
        display.apply(draft)


def test_the_first_two_words_are_not_deleted_where_focus_is_unknown():
    from voiceio.display import TypedText
    screen = _Windows()
    display = TypedText(screen, focus_probe=lambda: None)
    display.apply("red fox jumps")
    screen.focus = "B"
    _twice(display, "big dog jumps")
    assert screen.windows == {"A": "red fox", "B": "x" * 300}


def test_a_window_changed_while_waiting_for_a_held_key_loses_nothing(monkeypatch):
    from voiceio.display import TypedText
    from voiceio.typers import modifier_guard
    from voiceio.typers.base import KeystrokeTyper

    class Keys(KeystrokeTyper, _Windows):
        _type, _delete = _Windows.type_text, _Windows.delete_chars
    screen, waits = Keys(), []
    display = TypedText(screen, focus_probe=lambda: screen.focus)
    monkeypatch.setattr(modifier_guard, "wait_for_release", lambda: None)
    _twice(display, "They were a good many")

    def switch():
        waits.append(1)
        screen.focus = "B"
    monkeypatch.setattr(modifier_guard, "wait_for_release", switch)
    _twice(display, "There were a good many")
    assert screen.windows == {"A": "They were a good many", "B": "x" * 300}
    assert len(waits) == 1


def test_a_window_changed_during_a_long_deletion_stops_it(monkeypatch):
    import voiceio.display as d
    monkeypatch.setattr(d, "DELETE_SETTLE_SECS", 0)
    screen = _Windows()
    display = d.TypedText(screen, focus_probe=lambda: screen.focus)
    _twice(display, " ".join(["word"] * 40))
    keys = screen.delete_chars

    def delete_then_switch(n):
        keys(n)
        screen.focus = "B"
    screen.delete_chars = delete_then_switch
    display.apply("other " * 40, final=True)
    assert screen.deleted == [d.DELETE_PIECE]
    assert screen.windows["B"].startswith("x" * 300)
    assert len(screen.windows["A"]) == 199 - d.DELETE_PIECE


def test_words_lost_to_a_changed_window_are_reported(monkeypatch):
    monkeypatch.setattr("voiceio.display.DELETE_SETTLE_SECS", 0)
    screen = _Windows()
    s = _failing_session(screen, [" ".join(["word"] * 40)] * 2)
    keys = screen.delete_chars

    def delete_then_switch(n):
        keys(n)
        screen.focus = "B"
    screen.delete_chars = delete_then_switch
    text = " ".join(["other"] * 40)
    s._apply_correction(text, final=True)
    assert s._result == text and s.delivery_failed


def test_a_very_long_correction_is_quick():
    from voiceio.display import TypedText
    display = TypedText(_Windows(), focus_probe=lambda: "A")
    display.apply("a" * 16000, final=True)
    t0 = time.monotonic()
    display.clear()
    assert time.monotonic() - t0 < 1


def test_a_long_deletion_is_whole_and_cuts_no_character():
    from voiceio.display import TypedText
    family = "\U0001F468\u200D\U0001F469\u200D\U0001F467"     # one BackSpace, five code points
    screen, text = _Windows(), "ab " + family * 60
    deleted = []
    screen.delete_chars = deleted.append
    display = TypedText(screen, focus_probe=lambda: "A")
    display.apply(text, final=True)
    display.clear()
    assert sum(deleted) == 3 + 60 and len(deleted) > 1


def test_a_failed_final_deletes_nothing_for_a_shorter_draft():
    from voiceio.display import TypedText
    screen = _Windows()
    display = TypedText(screen, focus_probe=lambda: screen.focus)
    _twice(display, "one two three four")
    display.apply("one")
    display.commit_preview()
    assert screen.windows["A"] == "one two three four" and not screen.deleted
    assert display.best == "one two three four"


def _failing_session(typer, drafts):
    """A session whose drafts were shown and whose final decode then failed."""
    dec = FakeDecoder()
    s = StreamingSession(decoder=dec, typer=typer, recorder=MagicMock(sample_rate=16000))
    s._display._probe = lambda: typer.focus
    for draft in drafts:
        s._apply_correction(draft)
    dec.transcribe.side_effect = RuntimeError("no")
    return s


def test_words_that_may_have_arrived_are_not_typed_again():
    screen = _Windows()
    s = _failing_session(screen, ["one two", "one two", "one two three four"])
    keys = screen.type_text

    def dies(text):
        keys(" three")
        raise OSError("died halfway")
    screen.type_text = dies
    with contextlib.suppress(OSError):
        s._apply_correction("one two three four")
    screen.type_text = keys
    assert s.stop(np.zeros(32000, np.float32)) == "one two three four"
    assert screen.windows["A"] == "one two three" and s.delivery_failed


def test_held_back_words_reach_the_history_when_the_final_decode_fails():
    for current in (True, False):
        screen = _Windows()
        s = _failing_session(screen, ["Hello there friend"])
        s.set_is_current(lambda current=current: current)
        assert screen.windows["A"] == "Hello there"
        assert s.stop(np.zeros(32000, np.float32)) == "Hello there friend"
        assert screen.windows["A"] == ("Hello there friend" if current else "Hello there")
        assert not s.delivery_failed


def test_a_stuck_freeze_and_a_dead_typer_still_return_the_words(monkeypatch):
    monkeypatch.setattr("voiceio.streaming.transcribe_timeout", lambda secs: -1.9)
    screen = _Windows()
    s = _failing_session(screen, ["Hello there friend"])

    def dies(text):
        raise OSError("gone")
    screen.type_text = dies
    with s._freeze_lock:
        assert s.stop(np.zeros(32000, np.float32)) == "Hello there friend"
    assert s.delivery_failed


def test_no_thread_for_the_window_does_not_lose_the_tail(monkeypatch):
    from test_silent_tail import _stop
    rec, s, dec = _parakeet_rig()
    _frozen_then(rec, s, 40, 41)
    start = threading.Thread.start

    def refuse(self):
        if self.name == "decode-across":
            raise RuntimeError("can't start new thread")
        start(self)
    monkeypatch.setattr(threading.Thread, "start", refuse)
    _stop(rec, s)
    assert s.raw_final_text.startswith("W20 ") and s.raw_final_text.endswith(" w41.")


def test_a_cancel_does_not_wait_for_the_window():
    from voiceio.streaming import _Across
    rec, s, dec = _parakeet_rig()
    s._across[5] = _Across()        # a decode that hangs
    threading.Timer(0.2, lambda: setattr(s, "_cancelled", True)).start()
    t0 = time.monotonic()
    assert s._join(np.zeros(9), 5, "One two.", "Three four.", True) == "One two. Three four."
    assert time.monotonic() - t0 < 5


def test_the_window_is_a_copy_and_not_the_recording():
    rec, s, dec = _parakeet_rig()
    audio = np.zeros(16000 * 60, np.float32)
    assert s._window(audio, 16000 * 30, final=True).base is None


def test_a_conversation_reports_a_pause_without_the_window(monkeypatch):
    """Turn detection waits for on_settled: the window decode must not come first."""
    rec, s, dec = _parakeet_rig()
    s._on_settled, asked = (lambda *a: None), []
    monkeypatch.setattr(s, "_prepare_join", lambda: asked.append(1))
    monkeypatch.setattr(s, "_transcribe_and_apply", lambda *a, **k: s._stop_event.set())
    s._pending.set()
    s._worker_loop()
    assert not asked


@pytest.mark.parametrize("spoken,lost", [(1, False), (2, True), (0, False)])
def test_an_empty_final_result_loses_what_was_said_after_the_draft(spoken, lost):
    from voiceio.audio_source import SpeechSpans
    sr, dec, screen = 16000, FakeDecoder(), _Windows()
    s = StreamingSession(decoder=dec, typer=screen, recorder=MagicMock(sample_rate=sr))
    s._process_and_display("one two", np.zeros(sr, np.float32), final=False)
    dec.transcribe.return_value = ""
    spans = SpeechSpans(sr)
    spans.mark(0, 3 * sr, False)
    if spoken:
        spans.mark(0, spoken * sr, True)
    assert s.stop(np.full(3 * sr, 0.1, np.float32), spans) == "one two"
    assert (s.final_latency.get("decode_failed") is True) is lost


def _empty_final(typer, spoken, sr=16000):
    """A session whose final decode finds no word in 3 s, `spoken` of them speech."""
    from voiceio.audio_source import SpeechSpans
    dec, spans = FakeDecoder(), SpeechSpans(sr)
    dec.transcribe.return_value = ""
    s = StreamingSession(decoder=dec, typer=typer, recorder=MagicMock(sample_rate=sr))
    spans.mark(0, 3 * sr, False)
    spans.mark(0, spoken * sr, True)
    return s, lambda: s.stop(np.full(3 * sr, 0.1, np.float32), spans)


@pytest.mark.parametrize("draft,spoken,lost", [(2, 2, False), (2, 3, True), (0, 2, True), (0, 1, False)])
def test_an_empty_tail_after_a_freeze_loses_nothing_silently(draft, spoken, lost):
    screen = _Windows()
    s, stop = _empty_final(screen, spoken)
    s._frozen_raw, s._frozen_samples = "One two.", 16000
    if draft:
        s._process_and_display("One two. Three four", np.zeros(draft * 16000, np.float32), final=False)
    text = "One two. Three four" if draft else "One two."
    assert stop() == text == screen.windows["A"]
    assert (s.final_latency.get("decode_failed") is True) is lost


@pytest.mark.parametrize("preedit", [True, False])
def test_a_draft_that_waited_for_the_dictation_before_is_not_lost(preedit):
    typer = MagicMock(spec=StreamingTyper if preedit else TyperBackend)
    s, stop = _empty_final(typer, spoken=2)
    s.set_after(threading.Event())      # still typing
    s._process_and_display("one two", np.zeros(16000, np.float32), final=False)
    typer.type_text.assert_not_called()
    assert stop() == "one two" and s.final_latency["decode_failed"] is True
    typer.type_text.assert_called_once_with("one two")


def test_a_draft_that_ibus_did_not_take_is_not_typed():
    typer = MagicMock(spec=StreamingTyper)
    s, stop = _empty_final(typer, spoken=1)
    s._process_and_display("one two", np.zeros(16000, np.float32), final=False)
    typer.commit_text.side_effect = RuntimeError("gone")
    assert stop() == "one two" and s.delivery_failed and not s.typed_some


def test_a_draft_typed_in_part_is_not_typed_again():
    screen = _Windows()
    s = _failing_session(screen, [])
    keys = screen.type_text

    def times_out(text):
        keys("One t")
        raise HelperError("xdotool", "type", None)
    screen.type_text = times_out
    with contextlib.suppress(HelperError):
        s._apply_correction("One two three")
    screen.type_text = keys
    s.set_pipeline(MagicMock(rewrites=False))       # the app's style is known now
    for draft in ("One two three four", "One two three four five"):
        s._apply_correction(draft)
    s._apply_correction("One two three four five.", final=True)
    assert screen.windows["A"] == "One t" and s._result == "One two three four five."
    assert s.delivery_failed and s.typed_some


def test_a_typer_that_fails_is_replaced_after_this_dictation(monkeypatch):
    broken = []
    s = StreamingSession(decoder=FakeDecoder(), typer=MagicMock(spec=TyperBackend),
                         recorder=MagicMock(sample_rate=16000), on_typer_broken=lambda: broken.append(1))
    s._display.typer.name = "xdotool"

    def once():
        s._stop_event.set()
        raise HelperError("xdotool", "type", None)
    monkeypatch.setattr(s, "_transcribe_and_apply", once)
    s._pending.set()
    s._worker_loop()
    assert broken == [1]


@pytest.mark.parametrize("draft,typed,lost", [
    ("one too", "One two three.", True),            # older and poorer than the freeze
    ("One too three four", "One two three.", True),
    ("one two, three four", "one two, three four", False),
    ("One two three", "One two three.", False),     # nothing more was understood
    ("明天开会带上文件", "明天开会带上文件", False),
    ("明天去", "明天开会。", True),
])
def test_a_draft_replaces_the_frozen_text_only_to_go_on(draft, typed, lost):
    screen = _Windows()
    s, stop = _empty_final(screen, spoken=2)
    s._process_and_display(draft, np.zeros(2 * 16000, np.float32), final=False)
    s._frozen_raw, s._frozen_samples = "One two three." if draft.isascii() else "明天开会。", 16000
    assert stop() == typed == screen.windows["A"]
    assert (s.final_latency.get("decode_failed") is True) is lost


def test_words_scratched_while_the_one_before_is_typed_stay_scratched():
    typer = MagicMock(spec=StreamingTyper)
    s, stop = _empty_final(typer, spoken=2)
    s._pipeline = lambda raw, final=False: MagicMock(
        text="" if "scratch" in raw else raw, abort="scratch" in raw, timings={})
    s.set_after(threading.Event())
    for raw in ("one two", "one two scratch that"):
        s._process_and_display(raw, np.zeros(16000, np.float32), final=False)
    typer.clear_preedit.assert_not_called()         # that would be the other one's
    assert stop() == ""
    typer.type_text.assert_not_called()
    typer.commit_text.assert_not_called()


def test_a_withheld_preview_is_not_typed_in_part():
    s, stop = _empty_final(MagicMock(spec=StreamingTyper), spoken=1)
    s.set_is_current(lambda: False)
    s._process_and_display("one two", np.zeros(16000, np.float32), final=False)
    stop()
    assert not s.typed_some
