"""Where turns start and end in a stream of audio (server/conversation.py).

Silence is counted in audio, so nothing here waits: the first half scripts what
the decoder says at each pause, the second runs the real streaming session with
a scripted decoder.
"""
from __future__ import annotations

import json
import queue
import threading

import numpy as np
import pytest
from fakes import FakeDecoder, LevelVad

from voiceio.config import Config
from voiceio.core.decoders.base import DecodeError
from voiceio.core.engine import Engine
from voiceio.server.conversation import PAUSE_BACKOFF_SECS, WINDOW, Conversation
from voiceio.server.turn_end import turn_kind
from voiceio.typers.collecting import CollectingTyper

RATE = 16000
STEP = WINDOW / RATE
_rng = np.random.default_rng(1)


# ── how a sentence ends ──────────────────────────────────────────────────

@pytest.mark.parametrize("kind, text", [
    ("trailing", "Umm"), ("trailing", "Well, um."), ("trailing", "Check the tests and."),
    ("trailing", "First the parser,"), ("trailing", "Send it to the"),
    ("finished", "Lights off."), ("finished", "What is the disk at?"),
    ("unclear", "Go with plan A."), ("unclear", "lights off"), ("unclear", "I think so"),
    # and beyond the agreed examples
    ("trailing", "wait —"), ("trailing", "And then..."), ("trailing", "Call my"),
    ("trailing", "Uhh"), ("trailing", "If"), ("finished", "Mm-hmm."), ("finished", 'He said "go."'),
    ("finished", "Stop!"), ("unclear", "And?"), ("unclear", ""), ("unclear", "."),
])
def test_turn_kind_english(kind, text):
    assert turn_kind(text, "en") == kind == turn_kind(text, "en-US")


@pytest.mark.parametrize("kind, text", [
    ("trailing", "Mándalo a la"), ("trailing", "Revisa los tests y."), ("trailing", "Eh..."),
    ("trailing", "Quiero que"), ("trailing", "Primero el parser,"), ("trailing", "Eh"),
    ("finished", "Apaga la luz."), ("finished", "¿Qué?"), ("finished", "Sí."),
    ("finished", "¿Por qué?"), ("unclear", "Está bien, ¿eh?"), ("unclear", "apaga la luz"),
])
def test_turn_kind_spanish(kind, text):
    assert turn_kind(text, "es") == kind


def test_a_language_without_a_list_is_always_unclear():
    assert {turn_kind(t, "de") for t in ("Licht aus.", "und", "Also,")} == {"unclear"}
    assert turn_kind("Lights off.", "auto") == "unclear"


# ── turns, with a scripted decoder ───────────────────────────────────────

class ScriptedSession:
    """A StreamingSession whose decoder answers a pause at once."""

    raw_final_text = "raw"

    def __init__(self, call, source, on_interim, on_settled):
        self.call, self.source = call, source
        self.on_interim, self.on_settled = on_interim, on_settled
        self.interim_text = ""
        self.cancelled = False
        self.audio = None
        self.final_latency = {}

    def start(self):
        self.source.set_on_speech_pause(self._pause)

    def _pause(self):
        text = self.call.says.pop(0) if self.call.says else "Yes."
        if text is not SLOW:
            self.answer(text, self.source.n_samples)

    def answer(self, text, at):
        self.interim_text = text or ""
        self.on_settled(text, text or "", at)

    def detach(self):
        self.source.set_on_speech_pause(None)

    def cancel(self):
        self.cancelled = True

    def stop(self, audio, speech):
        assert speech.silent_after(len(audio), len(audio)) or not speech.heard
        self.audio = audio.copy()
        if self.call.broken:
            raise RuntimeError("no decoder")
        return self.interim_text


SLOW = object()     # the decoder has not answered yet


class Call:
    """A Conversation, its messages, and a clock that only a test moves."""

    def __init__(self, *says, **options):
        self.says = list(says)
        self.broken = False
        self.sent: list[dict] = []
        self.sessions: list[ScriptedSession] = []
        self.jobs = []          # work for the blocking thread
        self.hold = False       # keep it waiting
        self.commits: list[str] = []
        self.now = 1000.0
        self.talk = Conversation(
            self._session, LevelVad(), self.sent.append, post=lambda fn: fn(), run=self._run,
            commit=lambda audio, text, raw, failed: self.commits.append((text, "failed") if failed else text),
            clock=lambda: self.now, **options)

    def _session(self, *args):
        self.sessions.append(ScriptedSession(self, *args))
        return self.sessions[-1]

    def _run(self, fn):
        self.jobs.append(fn)
        if not self.hold:
            self.work()

    def work(self):
        while self.jobs:
            self.jobs.pop(0)()

    def hear(self, secs, level=0.5, frame=WINDOW * 2):
        pcm = pcm_of(secs, level)
        for i in range(0, len(pcm), frame):
            self.talk.feed(pcm[i:i + frame])

    def quiet(self, secs):
        self.hear(secs, 0.0)

    def quiet_until(self, kind, most=6.0):
        """Silence until that message; how long it took."""
        for n in range(1, int(most / STEP)):
            self.quiet(STEP)
            if kind in self.kinds():
                return n * STEP
        raise AssertionError(f"no {kind} in {self.kinds()}")

    def say(self, **message):
        self.talk.control(json.dumps(message))

    def kinds(self):
        return [m["type"] for m in self.sent]

    def take(self):
        got, self.sent[:] = self.sent[:], []
        return got


def pcm_of(secs, level=0.5):
    n = round(secs / STEP) * WINDOW
    tone = np.sign(_rng.standard_normal(n)) * level
    return (tone * 32767).astype("<i2").tobytes()


def test_one_turn_message_by_message():
    call = Call("Lights off.")
    call.quiet(STEP * 50)
    call.hear(1.0)
    call.quiet(1.0)
    start, maybe, end, final = call.take()
    assert start == {"type": "speech_start", "turn": 1, "at": 1.6}
    assert maybe == {"type": "maybe_end", "turn": 1, "text": "Lights off.",
                     "kind": "finished", "ends_in": 0.08}
    assert end == {"type": "end_of_turn", "turn": 1}
    assert final == {"type": "final", "turn": 1, "text": "Lights off.", "ms": 0,
                     "cut_short": False}
    assert call.commits == ["Lights off."]


@pytest.mark.parametrize("text, secs", [
    ("Lights off.", 0.5), ("lights off", 0.7), ("Check the tests and.", 2.0), ("", 0.7),
    (None, 0.7),        # the decode at the pause failed: the final tries again
])
def test_the_words_decide_how_long_to_wait(text, secs):
    call = Call(text)
    call.hear(1.0)
    assert secs <= call.quiet_until("end_of_turn") < secs + STEP
    assert ("maybe_end" in call.kinds()) == bool(text)


def test_a_pause_inside_a_sentence_is_taken_back():
    call = Call("Check the tests and.", "Check the tests and the docs.")
    call.hear(1.0)
    call.quiet(1.5)
    call.hear(0.5)
    call.quiet(1.0)
    call.hear(0.5)
    kinds = call.kinds()
    assert kinds == ["speech_start", "maybe_end", "resumed", "maybe_end", "end_of_turn", "final",
                     "speech_start"]
    assert call.sent[-2]["text"] == "Check the tests and the docs."
    assert call.sent[-1]["turn"] == 2


def test_a_stale_answer_is_ignored():
    """The decoder answers a pause after the speaker has gone on."""
    call = Call(SLOW)
    call.hear(1.0)
    call.quiet(0.45)
    at = call.sessions[0].source.n_samples
    call.hear(0.5)
    call.sessions[0].answer("Lights off.", at)
    call.quiet(0.3)
    assert call.kinds() == ["speech_start"]


def test_a_slow_decoder_delays_the_end_but_never_past_the_longest_wait():
    call = Call(SLOW, SLOW)
    call.hear(1.0)
    call.quiet(1.0)
    assert call.kinds() == ["speech_start"]
    session = call.sessions[0]
    session.answer("Lights off.", session.source.n_samples)
    assert call.kinds()[1:] == ["maybe_end", "end_of_turn", "final"]
    call.take()
    call.hear(1.0)
    assert 2.0 <= call.quiet_until("end_of_turn") < 2.0 + STEP


def test_a_turn_does_not_end_while_a_word_may_be_starting():
    call = Call(SLOW)
    call.hear(1.0)
    call.quiet(0.7)
    at = call.sessions[0].source.n_samples
    call.hear(STEP)
    call.sessions[0].answer("Lights off.", at)      # its wait is over by now
    call.hear(STEP * 2)
    assert call.kinds() == ["speech_start", "maybe_end", "resumed"]


@pytest.mark.parametrize("frame", [86, 7, 1, 10**9])
def test_any_frame_size_gives_the_same_messages(frame):
    """43 samples, half samples, and everything in one burst."""
    def run(frame):
        call = Call("Check the tests and.", "Check the docs.", "Yes.")
        audio = b"".join((pcm_of(0.96, 0), pcm_of(0.96), pcm_of(0.96, 0), pcm_of(0.96),
                          pcm_of(1.6, 0), pcm_of(0.32), pcm_of(0.96, 0)))
        for i in range(0, len(audio), frame):
            call.talk.feed(audio[i:i + frame])
        return call.sent
    assert run(frame) == run(WINDOW * 2)


def test_silence_and_clicks_are_not_turns():
    call = Call()
    for _ in range(50):
        call.quiet(1.0)
        call.hear(STEP * 2)
    assert call.sent == [] and call.sessions == []


def test_no_audio_between_turns_is_normal():
    call = Call("One.", "Two.")
    call.hear(1.0)
    call.quiet(1.0)
    call.take()
    call.now += 3 * 3600
    assert call.talk.check_in() is None
    call.talk.check()
    call.hear(1.0)
    call.quiet(1.0)
    assert call.kinds() == ["speech_start", "maybe_end", "end_of_turn", "final"]
    assert call.sent[0]["at"] == pytest.approx(2.0, abs=0.05)     # audio, not hours


def test_audio_that_stops_in_a_turn_drops_it():
    call = Call("One.", "Two.")
    call.hear(1.0)
    call.quiet(0.2)
    call.now += 9.9
    call.talk.check()
    assert call.kinds() == ["speech_start"] and 0 < call.talk.check_in() < 0.2
    call.now += 0.2
    call.talk.check()
    assert call.take()[-1] == {"type": "dropped", "turn": 1}
    assert call.sessions[0].cancelled and not call.commits
    call.hear(1.0)
    call.quiet(1.0)
    assert call.sent[0]["turn"] == 2 and call.sent[-1]["text"] == "One."


def test_audio_that_comes_back_in_time_goes_on():
    """A gap in a turn counts neither as speech nor as silence."""
    call = Call("Lights off.")
    call.hear(1.0)
    call.quiet(0.3)
    call.now += 8
    call.quiet(0.1)
    assert call.kinds() == ["speech_start"]
    call.quiet(0.2)
    assert call.kinds()[-1] == "final"


def test_a_turn_has_half_a_second_before_it_and_nothing_of_the_last_one():
    call = Call("One.", "Two.", "Three.")
    call.quiet(3.0)
    call.hear(0.96)
    call.quiet(0.54)
    call.hear(0.96)     # the second turn starts right after the first
    call.quiet(1.0)
    first, second = (s.audio for s in call.sessions)
    speech = int(np.argmax(np.abs(first) > 0.1))
    assert speech == 16 * WINDOW
    assert int(np.argmax(np.abs(second) > 0.1)) <= 2 * WINDOW


def test_what_came_before_a_gap_is_forgotten():
    call = Call("One.")
    call.talk.feed(pcm_of(1.0, 0.05) + b"\1")      # a room, and half a sample
    call.now += 60
    call.talk.feed(b"\0" + pcm_of(0.96))
    call.quiet(1.0)
    assert np.abs(call.sessions[0].audio[1]) > 0.4      # no room before the speech


def test_end_turn_and_discard():
    call = Call("Two.")
    call.say(type="discard")
    assert call.sent == []              # no turn: nothing to drop
    call.hear(1.0)
    call.say(type="end_turn")
    assert call.kinds() == ["speech_start", "end_of_turn", "final"]
    call.take()
    call.hear(1.0)
    call.say(type="discard")
    call.quiet(3.0)
    assert call.kinds() == ["speech_start"] and call.sessions[1].cancelled
    call.hear(1.0)
    call.quiet(1.0)
    assert call.sent[-1] == {"type": "final", "turn": 3, "text": "Two.", "ms": 0,
                             "cut_short": False}


class Voice:
    """A VoiceStream that says what the test says."""

    def __init__(self, score):
        self.now, self.heard = score, 0

    def add(self, audio):
        self.heard += len(audio)

    def score(self):
        return self.now


@pytest.mark.parametrize("score, text, secs", [
    (0.9, "Check the tests.", 0.5), (0.35, "Check the tests.", 0.7), (0.05, "Check the tests.", 2.0),
    (0.9, "lights off", 0.5),               # the text may not say it is over...
    (0.9, "Check the tests and", 2.0),      # ...but it may say it is not
])
def test_the_voice_says_when_a_turn_is_over(score, text, secs):
    call = Call(text, voice=lambda: Voice(score))
    call.hear(1.0)
    assert call.quiet_until("end_of_turn") == pytest.approx(secs, abs=STEP)


def test_the_voice_does_not_wait_for_the_text():
    call = Call(SLOW, voice=lambda: Voice(0.9))
    call.hear(1.0)
    assert call.quiet_until("end_of_turn") == pytest.approx(0.5, abs=STEP)
    assert "maybe_end" not in call.kinds()


def test_the_voice_may_make_up_its_mind_during_the_pause():
    voice = Voice(0.05)
    call = Call("Yes.", voice=lambda: voice)
    call.hear(1.0)
    call.quiet(1.0)
    assert call.sent[-1]["type"] == "maybe_end" and call.sent[-1]["kind"] == "trailing"
    voice.now = 0.5
    call.quiet(STEP)
    assert call.kinds()[-2:] == ["end_of_turn", "final"]


def test_each_turn_has_its_own_voice_and_hears_all_of_it():
    voices = []
    call = Call(voice=lambda: voices.append(Voice(0.9)) or voices[-1])
    for _ in range(2):
        call.hear(1.0)
        call.quiet(1.0)
    assert [v.heard for v in voices] == [len(s.audio) for s in call.sessions]
    # Nobody has measured the model in this language: the text decides.
    call = Call("Oui.", language="fr", voice=lambda: voices.append(Voice(0.9)) or voices[-1])
    call.hear(1.0)
    assert call.quiet_until("end_of_turn") == pytest.approx(0.7, abs=STEP) and len(voices) == 2


def test_end_turn_is_always_answered():
    """Whoever let go of a button waits for something."""
    call = Call("Two.")
    call.quiet(1.0)
    call.say(type="end_turn")
    assert call.take() == [{"type": "dropped", "turn": 1}]
    call.hear(1.0)
    call.hold = True
    call.say(type="end_turn")
    call.say(type="end_turn")           # the final of turn 2 is the answer
    call.hold = False
    call.work()
    assert [(m["type"], m["turn"]) for m in call.take()] == [
        ("speech_start", 2), ("end_of_turn", 2), ("final", 2)]


def test_end_turn_is_answered_after_a_discarded_final_too():
    call = Call()
    call.hold = True
    call.hear(1.0)
    call.say(type="end_turn")
    call.say(type="discard")
    call.say(type="end_turn")
    assert call.sent[-1] == {"type": "dropped", "turn": 2}
    call.take()
    call.work()
    assert call.sent == []


def test_discard_between_the_end_and_the_final():
    call = Call("One.")
    call.hold = True
    call.hear(1.0)
    call.quiet(1.0)
    assert call.kinds()[-1] == "end_of_turn"
    call.say(type="discard")
    call.work()
    assert call.kinds()[-1] == "end_of_turn" and not call.commits


def test_settings_count_from_the_next_turn():
    call = Call("lights off", "lights off", "Licht aus.", "Lights off.")
    call.hear(1.0)
    call.say(type="config", end_of_turn={"unclear": 1.5})
    assert call.quiet_until("end_of_turn") < 0.75
    call.take()
    call.hear(1.0)
    call.say(type="config", language="de")      # leaves the seconds alone
    assert 1.5 <= call.quiet_until("end_of_turn") < 1.55
    call.take()
    call.hear(1.0)
    assert 1.5 <= call.quiet_until("end_of_turn") < 1.55
    call.take()
    call.say(type="config", language="en", end_of_turn={})     # {}: the defaults again
    call.hear(1.0)
    assert call.quiet_until("end_of_turn") < 0.55


@pytest.mark.parametrize("bad", [
    {"end_of_turn": {"finished": 0.39}}, {"end_of_turn": {"unclear": 2.1}},
    {"end_of_turn": {"unclear": True}}, {"end_of_turn": {"unclear": "1"}},
    {"end_of_turn": {"trailing": float("nan")}}, {"end_of_turn": {"maybe": 1}},
    {"end_of_turn": {"unclear": 10 ** 400}},
    {"end_of_turn": 1}, {"language": "auto"}, {"language": 3}, {"language": "x" * 99},
])
def test_bad_settings_are_refused_whole(bad):
    call = Call("lights off")
    call.say(type="config", **{"end_of_turn": {"unclear": 1.5}, **bad})
    (error,) = call.take()
    assert (error["type"], error["code"]) == ("error", "bad_config")
    call.hear(1.0)
    assert call.quiet_until("end_of_turn") < 0.75


@pytest.mark.parametrize("message", ["{", "[]", "null", '{"type":"stop"}', "[" * 100_000])
def test_messages_it_does_not_know(message):
    call = Call()
    call.talk.control(message)
    assert [(m["type"], m["code"]) for m in call.sent] == [("error", "bad_message")]


def test_a_turn_ends_at_the_longest_length_and_the_next_goes_on():
    call = Call(max_secs=2.0)
    call.hear(3.0)
    end, final, start = call.sent[1:]
    assert end["type"] == "end_of_turn" and start == {**start, "type": "speech_start", "turn": 2}
    assert final["cut_short"] is True and "2 s limit" in final["why"]
    assert len(call.sessions[0].audio) <= 2.0 * RATE + WINDOW


def test_a_turn_always_gets_its_final():
    call = Call("Lights off.")
    call.broken = True
    call.hear(1.0)
    call.quiet(1.0)
    assert call.sent[-1]["type"] == "final" and call.sent[-1]["text"] == "Lights off."
    assert call.sent[-1]["failed"] is True


def test_the_end_of_a_turn_is_exact_when_the_client_says_it():
    """16,000 samples are 31 windows and a quarter: the quarter counts too."""
    call = Call()
    second = pcm_of(1.1)[:RATE * 2]
    call.talk.feed(second)
    call.say(type="end_turn")
    call.talk.feed(second)
    call.say(type="discard")
    call.talk.feed(second)
    call.say(type="end_turn")
    first, _, last = call.sessions
    assert len(first.audio) == RATE
    np.testing.assert_array_equal(first.audio, last.audio)      # nothing from the discarded one


def test_it_says_when_the_decoder_is_behind():
    call = Call()
    call.hold = True
    for _ in range(4):
        assert not call.talk.behind
        call.hear(0.5)
        call.quiet(1.0)
    assert call.talk.behind
    call.work()
    assert not call.talk.behind


def test_an_ended_turn_is_kept_when_the_client_is_cut_off():
    """With retention on: the phone was told "end_of_turn", which is binding."""
    call = Call("One.", "Two.", finish_ended=True)
    call.hold = True
    call.hear(1.0)
    call.quiet(1.0)
    call.hear(1.0)
    call.talk.close()
    call.work()
    assert call.commits == ["One."]
    assert [s.cancelled for s in call.sessions] == [False, True]


@pytest.mark.parametrize("unread, kept", [
    (['{"type": "discard"}'], []), (['{"type": "config"}', "[]", "no json"], ["One."]),
])
def test_a_discard_not_read_yet_still_counts_when_the_client_leaves(unread, kept):
    call = Call("One.", finish_ended=True)
    call.hold = True
    call.hear(1.0)
    call.quiet(1.0)
    call.talk.close(unread)
    call.work()
    assert call.commits == kept


def test_a_turn_whose_decode_failed_is_committed_as_such():
    call = Call("One.")
    call.hear(1.0)
    call.quiet(0.4)
    call.broken = True
    call.quiet(1.0)
    assert call.commits == [("One.", "failed")]


def test_the_clock_of_a_conversation_does_not_drift():
    """Samples short of a window were dropped at each gap, and not counted."""
    call = Call(*["Yes."] * 5)
    odd = pcm_of(1.0, 0.0)[:-300]       # not a whole number of windows
    sent = 0
    for _ in range(5):
        call.now += 5
        call.talk.feed(odd)
        sent += len(odd) // 2
    call.now += 5
    speech = pcm_of(0.5, 0.5)
    call.talk.feed(speech)
    (start,) = [m for m in call.sent if m["type"] == "speech_start"]
    assert abs(start["at"] - sent / 16000) < 0.02


def test_a_client_that_leaves_gets_nothing_more():
    call = Call("One.", "Two.")
    call.hold = True
    call.hear(1.0)
    call.quiet(1.0)
    call.hear(1.0)
    call.take()
    call.talk.close()
    call.work()
    assert call.sent == [] and not call.commits
    assert all(s.cancelled for s in call.sessions)


# ── with the real streaming session ──────────────────────────────────────

class Live:
    """Conversation + Engine + StreamingSession; only the decoder is scripted.
    Its threads' results come in when the test asks for the next message."""

    def __init__(self, text):
        cfg = Config()
        cfg.model.language = "en"
        self.decoder = FakeDecoder()
        self.decoder.transcribe.side_effect = text if callable(text) else None
        self.decoder.transcribe.return_value = text
        engine = Engine.from_config(cfg, decoder=self.decoder, prefix=False)
        self.inbox: queue.Queue = queue.Queue()
        self.sent: list[dict] = []
        self.talk = Conversation(
            lambda source, on_interim, on_settled: engine.session(
                source, CollectingTyper(), on_interim=on_interim, on_settled=on_settled,
                pause_backoff_secs=PAUSE_BACKOFF_SECS),
            LevelVad(), self.sent.append, post=self.inbox.put, run=lambda fn: fn(),
            commit=lambda *a: None)

    def hear(self, secs, level=0.5):
        self.talk.feed(pcm_of(secs, level))

    def until(self, kind):
        """Handle results until the client got that message."""
        while not any(m["type"] == kind for m in self.sent):
            self.inbox.get(timeout=20)()
        while self.sent.pop(0)["type"] != kind:
            pass

    def next(self, kind):
        while not any(m["type"] == kind for m in self.sent):
            self.inbox.get(timeout=20)()
        return next(m for m in self.sent if m["type"] == kind)


@pytest.mark.parametrize("secs", [0.2, 2.0, 6.0])      # 6 s: long enough to be frozen
def test_the_decode_at_the_pause_is_the_final_one(secs):
    live = Live("Set it to two point five.")
    live.hear(secs)
    live.hear(0.45, 0)
    maybe = live.next("maybe_end")
    assert maybe["text"] == "Set it to 2.5." and maybe["kind"] == "finished"
    decodes = live.decoder.transcribe.call_count
    live.hear(0.2, 0)
    assert live.next("final")["text"] == "Set it to 2.5."
    assert live.decoder.transcribe.call_count == decodes


def test_a_long_turn_is_cut_past_the_soft_end_of_its_last_word():
    """0.3 s after the last speech, as in a dictation; the pause comes earlier
    here (0.4 s, not 0.6), so the usual cut would be at the word's edge."""
    live = Live("Set it up.")
    live.hear(6.0)
    spoken = 6.0 // STEP * WINDOW
    live.hear(0.45, 0)
    live.next("maybe_end")
    frozen = [len(c.args[0]) for c in live.decoder.transcribe.call_args_list][-1]
    assert 0.25 * RATE < frozen - spoken < 0.35 * RATE


def test_a_pause_during_a_decode_is_answered_without_a_tick():
    """The worker looks once a second on its own; a turn must not wait for it."""
    from voiceio.audio_source import PushAudioSource
    from voiceio.streaming import StreamingSession

    class NoTick(threading.Event):
        def wait(self, timeout=None):
            return super().wait(60)

    begun, go = threading.Event(), threading.Event()

    def decode(audio, **_):
        begun.set()
        assert go.wait(20)
        return "Yes."

    decoder, source, answers = FakeDecoder(), PushAudioSource(detect_pauses=False), queue.Queue()
    decoder.transcribe.side_effect = decode
    session = StreamingSession(decoder, CollectingTyper(), source,
                               on_settled=lambda raw, text, at: answers.put(at))
    session._pending = NoTick()
    session.start()
    source.feed(np.ones(RATE, np.float32))
    source.notify_speech_pause()
    assert begun.wait(20)
    source.feed(np.ones(RATE, np.float32))
    source.notify_speech_pause()        # the first answer is still being made
    go.set()
    assert [answers.get(timeout=10), answers.get(timeout=10)] == [RATE, 2 * RATE]
    session.cancel()


def test_a_hesitation_the_pipeline_deletes_still_keeps_the_turn_open():
    live = Live("Um.")
    live.hear(0.5)
    live.hear(0.45, 0)
    maybe = live.next("maybe_end")
    assert (maybe["kind"], maybe["text"]) == ("trailing", "")
    live.hear(1.0, 0)
    assert "end_of_turn" not in [m["type"] for m in live.sent]
    live.hear(0.7, 0)
    assert live.next("final")["text"] == ""


def test_words_after_a_pause_are_in_the_final():
    live = Live(lambda audio, **_: "Check the tests and." if len(audio) < 2.2 * RATE
                else "Check the tests and the docs.")
    live.hear(1.0)
    live.hear(0.96, 0)
    live.until("maybe_end")
    live.hear(1.0)
    live.hear(0.45, 0)
    assert live.next("maybe_end")["text"] == "Check the tests and the docs."
    live.hear(0.3, 0)
    assert live.next("final")["text"] == "Check the tests and the docs."


def test_a_failed_decode_at_the_pause_is_tried_again():
    answers = [DecodeError("timeout")]

    def decode(audio, **_):
        if answers:
            raise answers.pop()
        return "Lights off."

    live = Live(decode)
    live.hear(0.5)
    live.hear(0.45, 0)
    live.inbox.get(timeout=20)()        # the answer: none
    assert [m["type"] for m in live.sent] == ["speech_start"]
    live.hear(0.4, 0)
    assert live.next("final")["text"] == "Lights off."


@pytest.mark.parametrize("before", ["", "Lights off."])
def test_a_failed_decode_is_not_silence(before):
    works = bool(before)

    def decode(audio, **_):
        if not works:
            raise DecodeError("timeout")
        return before

    live = Live(decode)
    live.hear(0.64)
    if before:
        live.hear(0.45, 0)
        live.next("maybe_end")
        works = False
        live.hear(0.64)
    live.talk.control('{"type": "end_turn"}')
    final = live.next("final")
    assert final["failed"] is True and final["text"] == before and final["cut_short"] is False


def test_a_failure_after_the_decode_is_not_silence_either(monkeypatch):
    def broken(*a, **k):
        raise RuntimeError("no rules")

    live = Live("Lights off.")
    monkeypatch.setattr("voiceio.core.pipeline.Pipeline.__call__", broken)
    live.hear(0.64)
    live.talk.control('{"type": "end_turn"}')
    assert live.next("final")["failed"] is True


def test_tiny_frames_keep_far_ahead_of_real_time():
    """A coarse guard, with the real voice detector: 60 s of audio in frames
    of 43 samples takes about a second. A cost that grows with the length of
    the call would show here long before a user hears it."""
    import time

    from voiceio.vad import SileroVad

    call = Call()
    call.talk._vad = SileroVad()
    pcm = pcm_of(60.0, 0.3)
    began = time.process_time()
    for i in range(0, len(pcm), 86):
        call.talk.feed(pcm[i:i + 86])
    assert time.process_time() - began < 30
