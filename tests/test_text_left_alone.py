"""Ordinary sentences the text rules used to change (reading 2 of 26 December
2026), and beside them what the rules are for."""
from __future__ import annotations

import pytest

from voiceio import clean_rules, style
from voiceio.commands import CommandProcessor
from voiceio.postprocess import cleanup, strip_disfluencies


@pytest.mark.parametrize("text", [
    "I didn't scratch that car.", "I can't undo that change.", "Will you correct that typo?",
    "Could you correct that?", "Let me correct that.", "I'll undo that.", "Don't undo that.",
    "We have to scratch that.", "The cat likes to scratch that itch.",
])
def test_an_editing_phrase_in_a_sentence_discards_nothing(text):
    parsed = CommandProcessor(editing=True).parse(text)
    assert not parsed.drops_all and parsed.text == text


@pytest.mark.parametrize("text", [
    "Scratch that.", "hello world scratch that", "Hello world. Scratch that.", "Monday, scratch that, Tuesday",
    "we meet at five, undo that", "hello world correct that", "One line.\nScratch that.",
])
def test_an_editing_command_still_works(text):
    assert CommandProcessor(editing=True).parse(text).drops_all


@pytest.mark.parametrize("language, text", [
    ("en", "My period is late."), ("en", "Our trial period ends tomorrow."), ("en", "I called Dash yesterday."),
    ("en", "The new line opens tomorrow."), ("en", "They start a new line of products."),
    ("it", "Il film è della New Line Cinema."), ("zh", "这部电影由 New Line Cinema 发行。"),
    ("ja", "配給は New Line Cinema です。"),
])
def test_a_noun_is_no_command(language, text):
    assert CommandProcessor().process(text, language) == text


@pytest.mark.parametrize("text, expected", [
    ('He said "no" period', 'He said "no".'),
    ("he said open quote no close quote period", 'he said "no".'),
    ("first item new line second item", "first item\nsecond item"),
    ("First item. New line. Second item", "First item.\nSecond item"),
    ("that is all period", "that is all."),
    ("wait dash stop", "wait -- stop"),
    ("go to https://x.org/?q=a,b comma please", "go to https://x.org/?q=a,b, please"),
    ("One two.\nThree comma four", "One two.\nThree, four"),
])
def test_spoken_commands(text, expected):
    assert CommandProcessor().process(text) == expected


@pytest.mark.parametrize("language, text", [
    ("auto", "Um 8 am Bahnhof."), ("auto", "Foi um a um."),
    ("en", "She said “uh-huh” and left."), ("en", 'She said "uh-huh." and left.'),
    ("fr", "J’écoute Umm Kulthum."), ("de", "Ich höre Umm Kulthum."),
    ("es", "Me gusta la música de Umm Kulthum."), ("pt", "Ouço Umm Kulthum."),
])
def test_no_filler(language, text):
    assert strip_disfluencies(text, language) == text


@pytest.mark.parametrize("language, text, expected", [
    ("auto", "Um so I was there.", "So I was there."), ("auto", "This is, um, a test.", "This is a test."),
    ("auto", "um it was in the car", "it was in the car"), ("en", "Umm Bob is here.", "Bob is here."),
    ("en", 'He said "um well" and left.', 'He said " well" and left.'),
])
def test_a_filler(language, text, expected):
    assert strip_disfluencies(text, language).lower() == expected.lower()


@pytest.mark.parametrize("language, text", [
    ("en", "Use https://example.com/search?q=Paris."), ("zh", "请访问 https://example.com/?id=5 查看详情。"),
    ("ja", "詳しくは https://example.jp/?id=5 を見てください。"), ("en", "Download the .zip file."),
    ("fr", "Envoie le fichier .env demain."), ("en", "git add .gitignore"), ("en", "git add ./src"),
    ("en", "cd ../src"), ("en", "cd .config"), ("en", "It costs .5 cents."),
    ("en", "Write to bob@example.com. Then go."),
])
def test_cleanup_keeps_addresses_and_dotted_names(language, text):
    assert cleanup(text, language) == text


@pytest.mark.parametrize("text, expected", [
    ("hello , world .", "Hello, world."), ("Well ...", "Well..."), ("What ? yes", "What? Yes"),
    ("See https://x.org/a . then go", "See https://x.org/a. then go"),
])
def test_cleanup_still_closes_up(text, expected):
    assert cleanup(text) == expected


@pytest.mark.parametrize("text", [
    "I used to have to have a permit.", "She thinks she thinks too much.", "He knows he knows nothing.",
    "The extra two make it five in total.", "Two and two make it four.",
    "You know, as I do, that this is wrong.", "You know, don't you, that he left?",
    "You know, for example, how it works.",
])
def test_clean_keeps_what_was_meant(text):
    assert clean_rules.clean(text) == text


@pytest.mark.parametrize("text, expected", [
    ("Meet me at 3, make it 4.", "Meet me at 4."), ("Meet me at 3, no wait, make it 4.", "Meet me at 4."),
    ("You know, the car is broken again.", "The car is broken again."),
    ("I want to go to go home.", "I want to go home."),
])
def test_clean_still_cleans(text, expected):
    assert clean_rules.clean(text) == expected


@pytest.mark.parametrize("language, text, expected", [
    ("de", "Wir treffen uns am 3.", None), ("auto", "Heute ist der 24.", None), ("cs", "Přijdu 24.", None),
    ("en", "We are 3.", "We are 3"), ("de", "Das kostet 300.", "Das kostet 300"), ("de", "Bis dann.", "Bis dann"),
])
def test_a_date_keeps_its_dot(language, text, expected):
    assert style.apply("casual", text, final=True, language=language) == (expected or text)
