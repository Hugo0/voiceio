"""The "clean" level without a model: deletes only what is certain.

Most rows are texts that must come back untouched: a rule that is wrong once
in a thousand dictations is worse than one that leaves a stutter in.
"""
from __future__ import annotations

import random
import time

import pytest

from voiceio import guard
from voiceio.clean_rules import clean

CLEANED = [
    # said twice
    ("I think the the build is broken.", "I think the build is broken."),
    ("The the build is broken.", "The build is broken."),
    ("I I I want to go home.", "I want to go home."),
    ("We, we should call them.", "We should call them."),
    ("We should we should call them.", "We should call them."),
    ("Can you, can you send it again?", "Can you send it again?"),
    ("Put it in the, in the shared folder.", "Put it in the shared folder."),
    ("Write a, write a test for this.", "Write a test for this."),
    ("What is the, what is the difference?", "What is the difference?"),
    ("I don't, I don't think so.", "I don't think so."),
    ("We're going to, we're going to move it.", "We're going to move it."),
    ("It works. And and it is fast.", "It works. And it is fast."),
    # cut off
    ("I wan- want to leave.", "I want to leave."),
    ("Exp- explain it to me.", "Explain it to me."),
    # asides between commas
    ("It was, like, really good.", "It was really good."),
    ("It's, you know, a big change.", "It's a big change."),
    ("The build is broken, you know, nobody noticed.", "The build is broken, nobody noticed."),
    ("I mean, we could just ship it.", "We could just ship it."),
    # taken back on the spot
    ("let's meet at 3 no wait make it 4", "let's meet at 4"),
    ("Let's meet at three, no wait, four.", "Let's meet at four."),
    ("The call is on Tuesday, no, Wednesday at noon.", "The call is on Wednesday at noon."),
    ("The call is on Tuesday, sorry, on Wednesday.", "The call is on Wednesday."),
    ("It costs 200 dollars, sorry, 220 dollars per month.", "It costs 220 dollars per month."),
    ("I'll be there at 3. Actually, make it 4.", "I'll be there at 4."),
    ("Send it to Anna, no wait, to Maria.", "Send it to Maria."),
    ("Move it to row 3, no, 4, no wait, 5.", "Move it to row 5."),
    ("Book it for March, I mean, April.", "Book it for April."),
]

UNTOUCHED = [
    # doubled on purpose
    "He had had enough of it.",
    "I know that that is wrong.",
    "What it is is a mistake.",
    "It was very very good.",
    "No, no, that is fine.",
    "Bye bye, see you later.",
    "It got better and better and better.",
    "Go step by step by step.",
    "Whatever it is it is not mine.",
    "If you can you can join us.",
    "What you do you do well.",
    "Do what you want, you want the best.",
    "After World War I I think things changed.",
    "Give you you own room.",
    "Is it on? On Monday it was.",
    "The best of the best of them.",
    "More and more and more people came.",
    "Turn left, left again, then right.",
    "The code is nine one one nine one one.",
    "The door is in, in my view, a bad place.",
    # a new start, not a repetition
    "The problem with the, the main problem is the cache.",
    "We need vitamin A a lot.",
    # hyphens
    "Both pre- and post-release notes are ready.",
    "Use a T- junction here.",
    # like, you know, I mean with a meaning
    "I like this one a lot.",
    "Things like, for example, the cache.",
    "You know the answer, right?",
    "Do you know, or should I ask?",
    "I mean it.",
    "We had, like, 20 people there.",
    "It is red, I mean, blue.",
    "It starts at three. I mean, four.  Or five.",
    "That is what I mean, and you know it.",
    # words of correction that correct nothing
    "There is no wait at the counter.",
    "He said no, wait for me.",
    "Sorry, I'm late.",
    "I'm sorry I missed the call at 3.",
    "We actually need 4 of them.",
    "I would rather take the train at 5.",
    "Make it 4 pages long.",
    "Make that a priority on Monday.",
    "The correction is on page 4.",
    "No, 4 is fine.",
    # what is taken back is not certain
    "We need 3, no wait, 4 people are coming.",
    "Is it at three? No, four.",
    "I don't want the 3, no wait, the 4.",
    "Not on Friday, no wait, on Thursday.",
    "Between 3 and 5, sorry, 4 and 6.",
    "Tom and Anna, sorry, Maria come on Friday.",
    "Send it to Anna Smith, no wait, Maria.",
    "It takes 3 days, no wait, 4 hours.",
    "On Friday at noon, no wait, Thursday.",
    "We sold 3 on Monday, no wait, Tuesday was better.",
    "I can't come, no wait, I can.",
    "The train was late, no wait, it was the bus.",
    "Move the 9 o'clock call, actually, cancel it.",
    # negations, numbers, names in ordinary sentences
    "I don't think we should ship this on Friday.",
    "She never said that she was not coming.",
    "Transfer 300 to the landlord and 40 to Tom.",
    "Neither Anna nor Maria has the key.",
    "Nobody told me that the office is closed.",
    "We can can the peaches ourselves.",
    "The one one of us wanted is gone.",
    "Version 1.2.3 is out, 1.2.4 is not.",
    "Call 555 0123 before 5 pm.",
    "It was 20 degrees, 20 degrees colder than here.",
    "",
    "Okay.",
    "First line.\nSecond line, with  two spaces.",
    # code
    "Run git push and then git push again.",
    "Set foo to foo dot bar.",
]

OTHER_LANGUAGES = [
    ("es", "No, no quiero que el el contrato se firme el lunes."),
    ("es", "Nos vemos a las 3, no, a las 4."),
    ("es", "No me digas que no, que no me lo creo."),
    ("es", "Quiero hablar con Ana, perdón, con María."),
    ("de", "Die, die das sagen, haben recht."),
    ("de", "Ich glaube, dass das das Problem ist."),
    ("de", "Wir treffen uns am Montag, nein, am Dienstag."),
    ("de", "Das ist nicht, nicht wirklich gut."),
    ("fr", "Nous nous sommes vus à 3 heures, non, à 4 heures."),
]


@pytest.mark.parametrize("said,want", CLEANED)
def test_cleaned(said, want):
    for language in ("en", "auto"):
        assert clean(said, language) == want
    assert clean(want) == want
    # The guard, written for models, agrees that nothing was lost.
    assert guard.check(said, want, "ramble", "en") == ""


@pytest.mark.parametrize("said", UNTOUCHED)
def test_untouched(said):
    assert clean(said, "en") == said


@pytest.mark.parametrize("language,said", OTHER_LANGUAGES)
def test_other_languages_pass_through(language, said):
    assert clean(said, language) == said
    assert clean(said, "auto") == said


def test_a_long_dictation_costs_a_few_milliseconds():
    text = " ".join(said for said, _ in CLEANED for _ in range(2))      # ~400 words
    clean(text)
    best = min(_timed(text) for _ in range(5))
    assert best < 0.05      # ~10x the budget, for a loaded machine


def _timed(text):
    start = time.perf_counter()
    clean(text)
    return time.perf_counter() - start


@pytest.mark.parametrize("text", [
    "If the limit is 10, make it 20.",
    "When it says 3, make it 4.",
    "Unless it is Friday, make it Monday.",
    "I know I know nothing.",
    "I know, I know nothing.",
    "He said he said no.",
    "To be or not to be, to be honest.",
    "I want to be, to be honest.",
])
def test_what_only_looks_like_a_slip_stays(text):
    assert clean(text) == text


def test_no_stray_comma_after_a_new_subject():
    assert clean("Monday, I mean, Tuesday, is fine.") == "Tuesday is fine."
    assert clean("On Monday, I mean, Tuesday, we leave.") == "On Tuesday, we leave."
    assert clean("If it is 10, no wait, make it 20, tell me.") == "If it is 20, tell me."


def test_an_error_inside_leaves_the_text(monkeypatch, caplog):
    monkeypatch.setattr(guard, "facts_in", lambda *a: 1 / 0)
    text = "Meet Anna at 3, no wait, 4."
    assert clean(text) == text
    assert "failed" in caplog.text and "Anna" not in caplog.text


def test_no_text_breaks_them(caplog):
    """Seeded: words of the texts above cut, doubled, swapped and mangled."""
    rng = random.Random(7)
    texts = [t for row in CLEANED for t in row] + list(UNTOUCHED)
    odd = ["1.2.3", "-", "—", "%", "-5%", "3k", "'s", "minus", "wan-", "sorry,", "no,", "I mean,", "you know,", "it", "²"]
    for _ in range(3000):
        words = rng.choice(texts).split(" ")
        for _ in range(rng.randint(1, 5)):
            i = rng.randrange(len(words) + 1)
            words[i:i + rng.randint(0, 2)] = rng.choice(([], [rng.choice(odd)], words[i:i + 2] * 2, words[:2][::-1]))
        text = " ".join(words)
        said = [w.lower().strip(".,") for w in text.split()]
        for word in clean(text).split():       # only ever deleted
            assert word.lower().strip(".,") in said
    assert "clean rules failed" not in caplog.text
