"""Repetition loops: seen while decoding, taken out of the text, and the audio
after one is not lost."""
import random

import numpy as np
import pytest

from test_cohere import _install_fake_stack
from voiceio.config import ModelConfig
from voiceio.core.bias import Bias
from voiceio.core.decoders import build_decoder, catalog, cohere
from voiceio.core.decoders.loops import collapse_loops, stuck

PROSE = ("the quick brown fox jumps over a lazy dog while seven small birds watch from "
         "an old tree near our house and nobody says anything about it until dinner is "
         "ready so we all go inside to eat soup with fresh bread and talk about work").split()


@pytest.mark.parametrize("text, left", [
    ("So check the log. check the log. check the log. check the log. Done.", "So check the log. Done."),
    ("go to the shop, go to the shop, go to the shop, go to", "go to the shop,"),
    ("yes " * 20 + "please", "yes please"),
    ("我们走吧" * 12 + "好", "我们走吧好"),
])
def test_a_loop_leaves_its_first_round(text, left):
    assert collapse_loops(text) == left


@pytest.mark.parametrize("text", [
    "", "No. No. No. I said no.", "I had had enough.", "ha ha ha ha",
    "we did it, we did it", "one two three one two three",
    "5 5 5 1 2 3 4 5 5 5", "0 0 0 0 0 0 0 0 0", " ".join(PROSE),
    "a list: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12",
    " ".join(random.Random(1).choices("0123456789", k=80)),
    "Set it to -5 degrees, then +5 degrees, then -5 degrees, then stop.",
    "It was $5 a piece, €5 a piece, £5 a piece.",
    "Turn left, turn right, go straight, turn left, go straight, turn right, turn right, "
    "go straight, turn left, turn left, go straight, turn right, turn left, go straight, "
    "go straight, turn left, turn right, turn left, go straight, turn right.",
])
def test_speech_stays_as_it_was_said(text):
    assert collapse_loops(text) == text


def test_a_loop_that_varies_goes_too():
    rng = random.Random(3)
    loop = [rng.choice(["and the number four", "and the four", "the number and four"]) for _ in range(30)]
    before, after = " ".join(PROSE[:20]), " ".join(PROSE[20:])
    text = collapse_loops(f"{before} {' '.join(loop)} {after}", was_stuck=True)
    assert text.startswith(before) and text.endswith(after)
    assert len(text.split()) < len(PROSE) + 20


@pytest.mark.parametrize("seed", range(5))
def test_collapsing_twice_changes_nothing_more(seed):
    rng = random.Random(seed)
    words = []
    for _ in range(6):
        phrase = rng.sample(PROSE, rng.randint(1, 6))
        words += phrase * rng.choice([1, 1, 2, 5, 15])
    once = collapse_loops(" ".join(words))
    assert collapse_loops(once) == once


def test_a_stuck_decoder_is_seen_in_its_tokens():
    said = list(range(100, 200))
    assert not stuck(said) and not stuck([]) and not stuck([7] * 10)
    assert stuck(said + [7] * 40)
    assert stuck(said + [1, 2, 3, 4, 5, 6, 7, 8, 9] * 4)
    assert not stuck(said + [1, 2, 3, 4, 5, 6, 7, 8, 9] * 3)
    assert not stuck([1, 2, 3] * 20 + said)         # it got out by itself


class _Model:
    """Loops on audio that holds the value 1, and with hotwords."""

    def __init__(self, dec, *, biased_only: bool):
        self.runs = []

        def generate(input_features, logits_processor=None, **kw):
            assert ("max_new_tokens" in kw) != (kw.get("stopping_criteria") == [cohere._stop_when_stuck])
            wav = input_features.data
            self.runs.append((wav.size, logits_processor is not None))
            loops = logits_processor is not None if biased_only else 1 in wav and wav.size > 11 * 16000
            return [[5] * 40 if loops else [wav.size]]
        dec._model.generate = generate
        dec._processor.decode = lambda ids, **kw: (
            ["over and out " * 9] if ids[0][0] == 5 else [f"said{ids[0][0]}"])


@pytest.fixture
def decoder(monkeypatch):
    _install_fake_stack(monkeypatch)
    dec = build_decoder(ModelConfig(name=catalog.COHERE_NANO, compute_type="auto"))
    monkeypatch.setattr(dec, "_logits_processors", lambda hotwords: ["lp"] if hotwords else None)
    return dec


def test_hotwords_that_start_a_loop_are_left_out_the_second_time(decoder):
    model = _Model(decoder, biased_only=True)
    wav = np.zeros(8 * 16000, dtype=np.float32)
    assert decoder.decode(wav, final=True, bias=Bias(hotwords="Kubernetes")).text == f"said{wav.size}"
    assert model.runs == [(wav.size, True), (wav.size, False)]


def test_what_was_said_after_a_loop_is_not_lost(decoder):
    model = _Model(decoder, biased_only=False)
    wav = np.zeros(20 * 16000, dtype=np.float32)
    wav[0] = 1
    text = decoder.decode(wav, final=True).text
    sizes = [n for n, _ in model.runs]
    assert sizes[0] == wav.size == sum(sizes[1:])       # then its two halves, all of it
    assert text == " ".join(f"said{n}" for n in sizes[1:])


@pytest.mark.parametrize("ends", [True, False])
def test_a_short_piece_is_decoded_to_its_end_in_the_last_try(decoder, ends):
    """Directions look like a loop. A decoder that gets out by itself was not in one."""
    said = "turn left go straight turn right turn right go straight turn left " * 5 + "stop"
    runs = []

    def generate(input_features, max_new_tokens=None, **kw):
        runs.append(max_new_tokens)
        return [[5] * 40 + [3] * (ends and max_new_tokens is not None)]
    decoder._model.generate = generate
    decoder._processor.tokenizer = type("T", (), {"eos_token_id": 3})()
    decoder._processor.decode = lambda ids, **kw: [said if runs[-1] else "turn left"]
    # Six words of a period, five times: cut to one round, but the end is there.
    text = decoder.decode(np.zeros(8 * 16000, dtype=np.float32), final=True).text
    assert runs == [None, 32 + 8 * 15] and text.startswith("turn left go straight")
    assert text.endswith("stop") or not ends


def test_a_draft_is_not_decoded_again(decoder):
    model = _Model(decoder, biased_only=True)
    res = decoder.decode(np.zeros(16000, dtype=np.float32), bias=Bias(hotwords="Kubernetes"))
    assert res.text == "over and out" and len(model.runs) == 1


def test_a_loop_is_logged_without_its_words(decoder, caplog):
    _Model(decoder, biased_only=True)
    decoder.decode(np.zeros(16000, dtype=np.float32), final=True, bias=Bias(hotwords="Kubernetes"))
    assert "repeated itself" in caplog.text
    assert "over" not in caplog.text and "Kubernetes" not in caplog.text


def test_audio_is_cut_where_it_is_quiet():
    wav = np.ones(30 * 16000, dtype=np.float32)
    wav[14 * 16000:15 * 16000] = 0
    a, b = cohere._halves(wav)
    assert 14 * 16000 <= a.size <= 15 * 16000 and a.size + b.size == wav.size
