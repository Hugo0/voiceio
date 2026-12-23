"""A pause is decoded once, at final quality, and a stop that follows without
another word types that text: no second decode of the same speech, and never
at the price of a word said in between."""
from __future__ import annotations

import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest
from fakes import FakeDecoder

from voiceio.audio_source import PushAudioSource, SpeechSpans
from voiceio.core.decoders.base import Bias
from voiceio.core.decoders.lanes import DualLane
from voiceio.streaming import StreamingSession
from voiceio.typers.base import StreamingTyper

SR = 16000
_rng = np.random.default_rng(3)


def speech(secs, level=0.1):
    return (_rng.standard_normal(int(SR * secs)) * level).astype(np.float32)


def room(secs):
    """A noisy room: between-words noise at 1/20 of the speaking level."""
    return speech(secs, 0.005)


class Source:
    """A recorder: audio so far, and what its VAD made of it."""

    sample_rate = SR

    def __init__(self):
        self.audio = np.zeros(0, dtype=np.float32)
        self.spans = SpeechSpans(SR)
        self.on_pause = None

    def add(self, samples, spoken):
        start = len(self.audio)
        self.audio = np.concatenate([self.audio, samples])
        self.spans.mark(start, len(self.audio), spoken)

    def get_audio_so_far(self):
        return self.audio

    def set_on_speech_pause(self, callback):
        self.on_pause = callback

    def speech_spans(self):
        return self.spans.copy()


@pytest.fixture
def take():
    """A session whose speaker said 2 s and then paused; not yet decoded."""
    src, dec = Source(), FakeDecoder()
    dec.transcribe.return_value = "Send it."
    s = StreamingSession(dec, MagicMock(spec=StreamingTyper), src)
    src.add(speech(2), True)
    src.add(room(0.7), False)
    s._on_vad_pause()
    return s, src, dec


def _stop(s, src):
    return s.stop(src.audio, src.speech_spans())


def test_stop_after_a_pause_decodes_nothing(take):
    s, src, dec = take
    s._transcribe_and_apply()
    assert dec.transcribe.call_args.kwargs["final"] is True
    s._display.typer.update_preedit.assert_called_with("Send it.")
    src.add(room(1.0), False)
    assert _stop(s, src) == "Send it."
    assert dec.transcribe.call_count == 1


def test_the_click_of_the_stop_key_is_not_speech(take):
    s, src, dec = take
    s._transcribe_and_apply()
    src.add(np.concatenate([room(0.5), speech(0.05, 0.3), room(0.1)]), False)
    _stop(s, src)
    assert dec.transcribe.call_count == 1


@pytest.mark.parametrize("level, heard", [
    (0.1, True),        # another word
    (0.03, False),      # a quiet word the VAD missed: its level tells
])
def test_a_word_after_the_pause_is_decoded(take, level, heard):
    s, src, dec = take
    s._transcribe_and_apply()
    src.add(speech(0.4, level), heard)
    dec.transcribe.return_value = "Send it. Now."
    assert _stop(s, src) == "Send it. Now."
    assert len(dec.transcribe.call_args.args[0]) == len(src.audio)


def test_audio_the_vad_has_not_judged_is_decoded(take):
    s, src, dec = take
    s._transcribe_and_apply()
    src.audio = np.concatenate([src.audio, room(0.3)])
    _stop(s, src)
    assert dec.transcribe.call_count == 2


def test_another_bias_is_another_decode(take):
    """On-screen terms arrive just after the start: they must reach the text."""
    s, src, dec = take
    s._transcribe_and_apply()
    s.set_bias(Bias(hotwords="Kalshi"))
    _stop(s, src)
    assert dec.transcribe.call_count == 2


def test_a_failed_pause_decode_is_not_silence(take):
    s, src, dec = take
    dec.transcribe.side_effect = RuntimeError("worker died")
    s._transcribe_and_apply()
    dec.transcribe.side_effect = None
    assert _stop(s, src) == "Send it."


def test_a_pause_that_looks_failed_is_decoded_in_full_at_the_stop(take):
    """Whisper: one pass at the pause, its retries only once the text is final."""
    s, src, dec = take
    dec.decode_once = MagicMock(return_value=None)
    s._transcribe_and_apply()
    assert dec.decode_once.call_count == 1 and not dec.transcribe.called
    s._display.typer.update_preedit.assert_not_called()
    assert _stop(s, src) == "Send it."
    assert dec.transcribe.call_args.kwargs["final"] is True


def test_a_long_pause_is_not_decoded_every_second(take):
    s, src, dec = take
    s._transcribe_and_apply()
    for _ in range(6):
        src.add(room(1.0), False)
        s._transcribe_and_apply()
    assert dec.transcribe.call_count == 1
    src.add(speech(1.5), True)      # and speech is picked up again
    s._transcribe_and_apply()
    assert dec.transcribe.call_count == 2


def test_frozen_text_is_shown_when_the_screen_is_behind_it():
    """A slow machine: 5 s are said before the first decode, which freezes them.
    The words appear then, not with the interim of whatever is said next."""
    src, dec = Source(), FakeDecoder()
    dec.transcribe.return_value = "The first sentence."
    s = StreamingSession(dec, MagicMock(spec=StreamingTyper), src)
    shown = s._display.typer.update_preedit
    src.add(speech(5), True)
    src.add(room(0.7), False)
    s._on_vad_pause()
    src.add(speech(0.5), True)      # and the speaker goes on
    s._transcribe_and_apply()
    assert s._frozen_samples and dec.transcribe.call_count == 1
    shown.assert_called_with("The first sentence.")

    dec.transcribe.return_value = "And the second one"
    src.add(speech(5), True)
    s._transcribe_and_apply()
    shown.assert_called_with("The first sentence. And the second one")
    # The next freeze covers less than what is shown: no words disappear.
    dec.transcribe.return_value = "And the second."
    s._pause_at = len(src.audio) - SR // 2
    s._transcribe_and_apply()
    shown.assert_called_with("The first sentence. And the second one")
    assert shown.call_count == 2


def test_freezing_a_settled_pause_reuses_its_text(take):
    s, src, dec = take
    s._transcribe_and_apply()
    src.add(room(2.5), False)
    s._on_vad_pause()               # the tail is over the 4 s minimum now
    s._transcribe_and_apply()
    assert s._frozen_raw == "Send it." and dec.transcribe.call_count == 1
    assert _stop(s, src) == "Send it."
    assert dec.transcribe.call_count == 1


def test_a_frozen_pause_shows_its_last_words():
    """The freeze used to leave the display to the next interim, which decoded
    silence and showed nothing: the last words appeared only after stop."""
    src, dec = Source(), FakeDecoder()
    dec.transcribe.return_value = "All of it, last words too."
    s = StreamingSession(dec, MagicMock(spec=StreamingTyper), src)
    src.add(speech(5), True)
    src.add(room(0.7), False)
    s._on_vad_pause()
    s._transcribe_and_apply()
    assert s._frozen_samples
    s._display.typer.update_preedit.assert_called_with("All of it, last words too.")


def _lanes(src):
    """Two lanes; the final one hangs in the pause decode until released."""
    draft, final = FakeDecoder(), FakeDecoder()
    started, release = threading.Event(), threading.Event()

    def slow(audio, final=False, context=None):
        started.set()
        release.wait(10)
        return "Send it."
    final.transcribe.side_effect = slow
    draft.transcribe.return_value = "Send it. Now."
    s = StreamingSession(DualLane(draft, final), MagicMock(spec=StreamingTyper), src)
    s.start()
    src.add(speech(2), True)
    src.add(room(0.7), False)
    src.on_pause()
    assert started.wait(5)
    return s, draft, final, release


def test_stop_waits_for_a_pause_decode_in_flight_instead_of_repeating_it():
    src = Source()
    s, draft, final, release = _lanes(src)
    threading.Timer(0.3, release.set).start()
    assert _stop(s, src) == "Send it."
    assert final.transcribe.call_count == 1
    draft.transcribe.assert_not_called()


def test_new_speech_does_not_queue_behind_a_pause_decode():
    src = Source()
    s, draft, final, release = _lanes(src)
    src.add(speech(0.5), True)
    t0 = time.monotonic()
    assert _stop(s, src) == "Send it. Now."
    assert time.monotonic() - t0 < 2
    assert draft.transcribe.call_args.kwargs["final"] is True
    release.set()


def test_no_pause_decode_starts_after_stop(take):
    s, src, dec = take
    s._stop_event.set()
    assert s._settle(src.audio, src.audio) is None
    dec.transcribe.assert_not_called()


def test_every_interim_of_a_one_quality_decoder_counts():
    """Parakeet decodes drafts and finals the same way."""
    src, dec = Source(), FakeDecoder()
    dec.name = "parakeet-tdt-0.6b-v2"
    dec.transcribe.return_value = "Send it."
    s = StreamingSession(dec, MagicMock(spec=StreamingTyper), src)
    src.add(speech(2), True)
    src.add(room(0.4), False)       # no pause reported yet
    s._transcribe_and_apply()
    src.add(room(0.2), False)
    assert _stop(s, src) == "Send it."
    assert dec.transcribe.call_count == 1


def _parakeet():
    src, dec = Source(), FakeDecoder()
    dec.name = "parakeet-tdt-0.6b-v2"
    dec.transcribe.return_value = "Send it"
    s = StreamingSession(dec, MagicMock(spec=StreamingTyper), src)
    src.add(speech(2), True)
    src.add(room(0.012), False)         # an interim right after the last word
    s._transcribe_and_apply()
    return s, src, dec


def test_a_decode_that_clips_the_last_word_is_not_the_final_text():
    s, src, dec = _parakeet()
    src.add(room(0.5), False)
    dec.transcribe.return_value = "Send it."
    assert _stop(s, src) == "Send it."
    assert dec.transcribe.call_count == 2


def test_the_pause_after_a_clipped_decode_is_decoded_so_the_stop_is_not():
    s, src, dec = _parakeet()
    src.add(room(0.6), False)
    s._on_vad_pause()
    dec.transcribe.return_value = "Send it."
    s._transcribe_and_apply()
    assert dec.transcribe.call_count == 2
    src.add(room(1.0), False)
    s._transcribe_and_apply()
    assert _stop(s, src) == "Send it."
    assert dec.transcribe.call_count == 2


@pytest.mark.parametrize("frozen", [False, True])
def test_without_a_vad_a_quiet_last_word_is_decoded(frozen):
    """The server has none: words 16 dB below the ones before them were taken
    for silence, not shown and missing from the final text."""
    src, dec = PushAudioSource(), FakeDecoder()
    dec.transcribe.return_value = "Send it."
    s = StreamingSession(dec, MagicMock(spec=StreamingTyper), src)
    src.feed(speech(5 if frozen else 2))
    src.feed(room(0.7))
    s._on_vad_pause()
    s._transcribe_and_apply()
    assert bool(s._frozen_samples) == frozen
    src.feed(speech(0.7, 0.012))
    src.feed(room(0.4))
    dec.transcribe.return_value = "Now." if frozen else "Send it. Now."
    s._transcribe_and_apply()
    s._display.typer.update_preedit.assert_called_with("Send it. Now.")
    n = dec.transcribe.call_count
    src.feed(speech(0.7, 0.012))
    assert s.stop(src.get_audio_so_far()) == "Send it. Now."
    assert dec.transcribe.call_count == n + 1


def test_without_speech_before_there_is_nothing_to_compare_with():
    s = StreamingSession(FakeDecoder(), MagicMock(spec=StreamingTyper), Source())
    quiet = np.zeros(SR * 3, dtype=np.float32)
    assert not s._quiet_after(quiet, SR, SR * 3, final=False)


@pytest.mark.parametrize("frozen", [False, True])
def test_a_short_word_the_vad_missed_is_decoded(frozen):
    """A 0.2 s "no" is loud in two 100 ms windows, as a key press can be."""
    src, dec = Source(), FakeDecoder()
    dec.transcribe.return_value = "Send it."
    s = StreamingSession(dec, MagicMock(spec=StreamingTyper), src)
    src.add(speech(5 if frozen else 2), True)
    src.add(room(0.7), False)
    s._on_vad_pause()
    s._transcribe_and_apply()
    assert bool(s._frozen_samples) == frozen
    src.add(np.concatenate([room(0.5), speech(0.2, 0.05), room(0.3)]), False)
    dec.transcribe.return_value = "No." if frozen else "Send it. No."
    assert _stop(s, src) == "Send it. No."
