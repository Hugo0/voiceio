"""Vocabulary and corrections leave addresses, opposites, grammar and
contractions alone (reading 2 of 26 December 2026)."""
from __future__ import annotations

import pytest

from voiceio import addresses
from voiceio.corrections import CorrectionDict
from voiceio.vocabulary import NearMisses


@pytest.mark.parametrize("text, found", [
    ("Write to a-b+c@example.com.", ["a-b+c@example.com"]),
    ("See https://x.org/a?b=c, then go.", ["https://x.org/a?b=c"]),
    ("(www.voiceio.dev)", ["www.voiceio.dev"]),
    ("open ~/notes/a.md and ./src and /etc", ["~/notes/a.md", "./src", "/etc"]),
    ("in src/main.py or C:\\Users\\me", ["src/main.py", "C:\\Users\\me"]),
    ("请访问 https://example.com/?id=5 查看", ["https://example.com/?id=5"]),
    ("and/or 80 km/h, a @ b, he said", []),
    ("nothing here", []),
])
def test_addresses_are_found(text, found):
    assert [text[a:b] for a, b in addresses.spans(text)] == found


@pytest.mark.parametrize("language, terms, text, expected", [
    ("en", ["publish"], "Please unpublish the article.", None),
    ("en", ["archive"], "Please unarchive the project.", None),
    ("en", ["reviewed"], "This code is unreviewed.", None),
    ("en", ["Allison"], "Send it to alysson-work@example.com and alysson+work@example.com.", None),
    ("en", ["Allison"], "Call Alysson, not Allison.", None),
    ("en", ["Allison"], "Call Allison instead of Alysson.", None),
    ("en", ["Allison"], "Call Alysson about it.", "Call Allison about it."),
    ("en", ["Quillhaven"], "We go to Quilhaven.", "We go to Quillhaven."),
    ("en", ["kubectl"], "Run kubectk again.", "Run kubectl again."),
    ("de", ["Projektplan"], "Wir prüfen die Projektpläne.", None),
    ("de", ["Hoffmann"], "Frau Hoffman kommt.", None),       # a name German has
    ("fr", ["télétravail"], "Elle télétravaille demain.", None),
    ("es", ["teletrabajo"], "Ella teletrabaja desde casa.", None),
    ("pt", ["teletrabalho"], "Ela teletrabalha em casa.", None),
    ("it", ["microservizio"], "Usiamo tre microservizi.", None),
    ("it", ["Quillhaven"], "Andiamo a Quilhaven.", "Andiamo a Quillhaven."),
])
def test_only_a_misspelling_is_respelled(language, terms, text, expected):
    assert NearMisses(terms, [], language).apply(text) == (expected or text)


@pytest.mark.parametrize("wrong, right, text, expected", [
    ("won", "Juan", "I won't go. I won’t.", None),
    ("don", "Dawn", "I don’t agree.", None),
    ("hui", "Huy", "On se voit aujourd’hui.", None),
    ("hui", "Huy", "C'est l'ami d'hui.", "C'est l'ami d'Huy."),
    ("won", "Juan", "won's car, and won'll come", "Juan's car, and Juan'll come"),
    ("Alysson", "Allison", "To alysson@example.com, for alysson.", "To alysson@example.com, for Allison."),
    ("voiceio.def", "voiceio.dev", "See voiceio.def.", "See voiceio.dev."),
    ("www.voice.dev", "www.voiceio.dev", "See www.voice.dev.", "See www.voiceio.dev."),
    ("new york", "NYC", "It is new\n\nYork is next. New  York!", "It is new\n\nYork is next. NYC!"),
])
def test_a_correction_changes_whole_words_only(tmp_path, wrong, right, text, expected):
    rules = CorrectionDict(tmp_path / "corrections.json")
    rules.add(wrong, right)
    assert rules.apply(text) == (expected or text)
