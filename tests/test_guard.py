"""guard.check: which rewrites of a dictation may replace it. Invented cases.

Each row: mode, said, wrote, and "" (accepted) or the reason it is refused.
"""
from __future__ import annotations

import time

import pytest

from voiceio.guard import LANGUAGES, check, cues_in, facts_in, language_of, tokens

OK = ""
ENGLISH = [
    # ── the speaker took it back: the new version replaces the old ──
    ("clean", "let's meet at 3 no wait make it 4", "let's meet at 4", OK),
    ("clean", "send it to Anna sorry to Maria today", "send it to Maria today", OK),
    ("clean", "Let's meet at 3, no, 4.", "Let's meet at 4.", OK),
    ("clean", "We need nine, sorry, ten chairs.", "We need ten chairs.", OK),
    ("clean", "The call is on Friday, no wait, Thursday.", "The call is on Thursday.", OK),
    ("clean", "Book it for March, I mean April.", "Book it for April.", OK),
    ("clean", "Ask Tom, or rather Priya, about it.", "Ask Priya about it.", OK),
    ("clean", "It costs 20 actually 25 dollars.", "It costs 25 dollars.", OK),
    ("clean", "Move it to row 3, no 4, no wait, 5.", "Move it to row 5.", OK),
    ("clean", "Meet on Friday at 3, no wait, Saturday at 4.", "Meet on Saturday at 4.", OK),
    ("clean", "I can't come, no wait, I can come.", "I can come.", OK),
    ("clean", "We took the train, scratch that, we took the bus.", "we took the bus.", OK),
    ("ramble", "so let's meet at 3 no wait make it 4 at the office", "Let's meet at 4 at the office.", OK),
    ("ramble", "send the invoice to Anna, sorry, to Maria, by Friday", "Send the invoice to Maria by Friday.", OK),
    ("ramble", "we have twenty, no wait, thirty guests", "We have 30 guests.", OK),
    # ── the model kept the wrong one, or dropped both ──
    ("clean", "let's meet at 3 no wait make it 4", "let's meet at 3", "numbers"),
    ("clean", "send it to Anna sorry to Maria today", "send it to Anna today", "names"),
    ("clean", "The call is on Friday, no wait, Thursday.", "The call is on Friday.", "names"),
    ("ramble", "let's meet at 3 no wait make it 4", "Let's meet.", "numbers"),
    ("ramble", "invite Tom and Anna, sorry, Maria", "Invite Maria.", "names"),
    # ── a number lost, changed or invented ──
    ("ramble", "transfer 300 to the landlord on Monday", "Transfer 800 to the landlord on Monday.", "numbers"),
    ("ramble", "transfer 300 to the landlord on Monday", "Transfer the rent to the landlord on Monday.", "numbers"),
    ("ramble", "we need three servers in the new region", "We need four servers in the new region.", "numbers"),
    ("ramble", "we need three servers in the new region", "We need servers in the new region.", "numbers"),
    ("ramble", "put 15 people in room 4", "Put 4 people in room 15.", "numbers"),
    ("ramble", "the fee went up last year", "The fee went up 10% last year.", "numbers"),
    ("ramble", "call the second supplier tomorrow", "Call the third supplier tomorrow.", "numbers"),
    ("ramble", "at 3 bring the boxes actually we need 4 people there", "We need 4 people there with boxes.", "numbers"),
    ("clean", "take 2 pills in the morning", "take pills in the morning", "numbers"),
    ("clean", "version 1.19 is out now", "version 1.9 is out now", "numbers"),
    ("clean", "we shipped 1 fix today", "we shipped one fix today", "numbers"),
    ("fix", "the port is 8080 on that box", "the port is 8000 on that box", "numbers"),
    ("grammar", "it take 5 day to ship", "It takes 6 days to ship.", "numbers"),
    ("grammar", "we was three people there", "We were two people there.", "numbers"),
    # ── the same number written another way ──
    ("ramble", "we need three servers in the new region", "We need 3 servers in the new region.", OK),
    ("ramble", "it cost two thousand five hundred euros", "It cost 2,500 euros.", OK),
    ("ramble", "about five million people live there", "About 5 million people live there.", OK),
    ("ramble", "about 5 million people live there", "About 5,000,000 people live there.", OK),
    ("ramble", "the call is at 4:00 pm today", "The call is at 4 pm today.", OK),
    ("ramble", "it grew by 15 percent, 15 percent in a year", "It grew by 15% in a year.", OK),
    ("ramble", "the first one was cheap and the build is fine", "The build is fine and the first one was cheap.", OK),
    ("ramble", "wait a second, the build is green again", "The build is green again.", OK),
    ("ramble", "two things for today first the release second the budget",
     "For today:\n- The release\n- The budget", OK),
    ("ramble", "buy 2 tickets for the release and the party", "- Buy tickets for the release\n- Buy tickets for the party", "numbers"),
    # ── a negation lost, added or moved ──
    ("ramble", "I don't think we should ship this on Friday", "I think we should ship this on Friday.", "negation"),
    ("ramble", "I think we should ship this on Friday", "I don't think we should ship this on Friday.", "negation"),
    ("ramble", "I don't think we should ship but tell Anna about the budget",
     "I think we should ship but do not tell Anna about the budget.", "negation"),
    ("ramble", "the export never worked without the plugin", "The export worked with the plugin.", "negation"),
    ("ramble", "nobody has tested the installer yet", "The installer has been tested.", "negation"),
    ("ramble", "we do not have a backup of the server", "We don't have a backup of the server.", OK),
    ("ramble", "I cannot make it to dinner tonight", "I can't make it to dinner tonight.", OK),
    ("ramble", "it's not, it's not that the test is slow", "It's not that the test is slow.", OK),
    ("ramble", "I can't come to dinner, no wait, I can come", "I can come to dinner.", OK),
    ("ramble", "it's not ready, sorry, the bus was late", "It's ready. The bus was late.", "negation"),
    ("clean", "we can't ship this today", "we can ship this today", "negation"),
    ("clean", "we should not ship this today", "we should ship this today", "negation"),
    ("clean", "he said no but she said yes", "he said she said yes", "negation"),
    ("clean", "the build passed but I don't know we should check it again",
     "the build passed we should check it again", OK),
    ("clean", "I don't know whether the build passed today", "whether the build passed today", "negation"),
    ("fix", "we can now merge the change today", "we can not merge the change today", "negation"),
    ("fix", "I know what you mean by that", "I no what you mean by that", "negation"),
    ("grammar", "she don't like the plan", "She doesn't like the plan.", OK),
    ("grammar", "she don't like the plan", "She does like the plan.", "negation"),
    # ── names and days ──
    ("ramble", "ask Priya to review the contract", "Ask someone to review the contract.", "names"),
    ("ramble", "ask Priya to review the contract", "Ask Daniel to review the contract.", "names"),
    ("ramble", "the review is on Monday morning", "The review is on Sunday morning.", "names"),
    ("ramble", "the review is in the morning", "On Tuesday the review is in the morning.", "names"),
    ("ramble", "what is the capital of france", "The capital of France is Paris.", "names"),
    ("ramble", "we should ask the lawyer first", "We should ask Attorney Goldberg first.", "names"),
    ("clean", "Please tell Ingrid that it works.", "Please tell that it works.", "names"),
    ("fix", "I talked to chris chat about the bug", "I talked to Crisp chat about the bug", OK),
    ("fix", "We run it on Cooper Netties at work now", "We run it on Kubernetes at work now", OK),
    ("ramble", "we run it on cooper netties at work", "We run it on Kubernetes at work.", OK),
    ("ramble", "Tell Anna's team that it works.", "Tell Anna that it works for the team.", OK),
    # ── only deleting: filler, repetitions, false starts ──
    ("clean", "so um we should like ship the thing today", "we should ship the thing today", OK),
    ("clean", "the the build passed on the first try", "the build passed on the first try", OK),
    ("clean", "I went I walked home after work", "I walked home after work", OK),
    ("clean", "we could you know just ship it", "we could just ship it", OK),
    ("clean", "I think we should, we should move the call", "I think we should move the call", OK),
    ("clean", "by the way the door is open and the light is on", "the door is open and the light is on", OK),
    ("clean", "We had explained it to the team already", "We explained it to the team already", "deleted_content"),
    ("clean", "The report is late, sorry, the bus broke down.", "the bus broke down.", "deleted_content"),
    ("clean", "The report is late the bus broke down.", "the bus broke down.", "deleted_content"),
    ("clean", "please run the full test suite tonight", "please run the test suite tonight", "deleted_content"),
    ("clean", "maybe we should wait for the review", "we should wait for the review", "deleted_content"),
    ("clean", "we ship the thing today", "we ship the whole thing today", "inserted"),
    ("clean", "the server crashed at midnight during the backup", "the machine went down at noon while copying files", "reworded"),
    ("clean", "ship the notes and the build", "**ship** the notes and the build", "markdown"),
    # ── free edits that lose or answer what was said ──
    ("ramble", "the parser reads the whole config file and then validates every single entry",
     "The parser reads the file.", "deleted_content"),
    ("ramble", "can you check why the deploy broke?", "The deploy broke because of a timeout.", "answered"),
    ("ramble", "it works now, right?", "It works now.", OK),
    ("ramble", "please check the server", "I'm sorry, I cannot help with that.", "refusal"),
    ("ramble", "ship it", "word " * 100, "expanded"),
    ("grammar", "this is a much longer piece of text that should not shrink", "x", "collapsed"),
    ("ramble", "so basically what I was thinking is that we should maybe move the standup to ten",
     "I think we should maybe move the standup to 10.", OK),
    ("fix", "run the crons now please", "run the crons now please and also do many other things", "wordcount"),
    ("fix", "we deployed the crons on the server", "the cron jobs were rolled out yesterday", "names"),
    # ── the user's own prompt may ask for anything ──
    ("custom", "I don't have 3 tickets for Anna", "Ich habe keine Karten", OK),
    ("custom", "ship it", "word " * 100, "expanded"),
    ("custom", "ship it now", "As an AI language model, I cannot.", "refusal"),
]
OTHER_LANGUAGES = [
    ("es", "clean", "nos vemos a las 3 no espera a las 4", "nos vemos a las 4", OK),
    ("es", "clean", "díselo a Ana, perdón, a María hoy", "díselo a María hoy", OK),
    ("es", "ramble", "no creo que debamos lanzarlo el viernes", "Creo que debemos lanzarlo el viernes.", "negation"),
    ("es", "ramble", "necesitamos tres mesas para la cena", "Necesitamos cuatro mesas para la cena.", "numbers"),
    ("es", "ramble", "somos treinta y cinco personas", "Somos 35 personas.", OK),
    ("de", "clean", "wir treffen uns um 3 nein warte um 4", "wir treffen uns um 4", OK),
    ("de", "clean", "der Termin ist am Montag, nein, am Dienstag", "der Termin ist am Dienstag", OK),
    ("de", "ramble", "ich glaube nicht dass wir das heute schaffen", "Ich glaube, dass wir das heute schaffen.", "negation"),
    ("de", "ramble", "wir haben keine Zeit für den Umbau", "Wir haben Zeit für den Umbau.", "negation"),
    ("de", "ramble", "es kommen fünfundzwanzig Gäste zur Feier", "Es kommen 25 Gäste zur Feier.", OK),
    ("de", "ramble", "es kommen fünfundzwanzig Gäste zur Feier", "Es kommen 52 Gäste zur Feier.", "numbers"),
    # no cue list: a number that goes is a number lost
    ("fr", "clean", "on se voit à 3 non attends à 4", "on se voit à 4", "numbers"),
    ("fr", "clean", "le le train part à 9 heures", "le train part à 9 heures", OK),
]


@pytest.mark.parametrize("mode,said,wrote,reason", ENGLISH)
def test_english(mode, said, wrote, reason):
    assert check(said, wrote, mode, "en") == reason
    assert check(said, wrote, mode, "auto") == reason


@pytest.mark.parametrize("language,mode,said,wrote,reason", OTHER_LANGUAGES)
def test_other_languages(language, mode, said, wrote, reason):
    assert check(said, wrote, mode, language) == reason
    assert check(said, wrote, mode, "auto") == reason


@pytest.mark.parametrize("said", sorted({row[1] for row in ENGLISH}))
@pytest.mark.parametrize("mode", ["fix", "grammar", "clean", "ramble"])
def test_an_unchanged_text_is_always_accepted(mode, said):
    assert check(said, said, mode, "en") == ""


def test_the_words_of_a_command_are_not_a_cue():
    lang = LANGUAGES["en"]
    assert cues_in(tokens("He said no and left"), lang) == []
    assert len(cues_in(tokens("at 3, actually, no, wait, make it 4"), lang)) == 1


def test_facts():
    found = facts_in(tokens("Tell Anna on Friday that 2,300 people and twenty five dogs came in March"), LANGUAGES["en"])
    assert [(f.kind, f.value) for f in found] == [
        ("name", "anna"), ("day", "friday"), ("number", "2300"), ("number", "25"), ("month", "march")]


@pytest.mark.parametrize("text,code", [
    ("we should ship it today", "en"), ("no creo que esté listo", "es"), ("das ist nicht fertig", "de"),
    ("je pense que le train est là", "fr")])
def test_auto_reads_the_language_from_the_text(text, code):
    assert language_of(text, "auto") is LANGUAGES[code]


def test_costs_nothing_beside_a_model():
    said = "I think we should meet Anna at 3, no wait, at 4, and bring 15 people. " * 12
    start = time.perf_counter()
    check(said, said.replace("3, no wait, at ", ""), "ramble", "en")
    assert time.perf_counter() - start < 0.25


def test_both_llm_paths_use_it(monkeypatch):
    """The rewrite that got through: `ramble` dropped the "don't"."""
    from voiceio import llm_api
    from voiceio.config import CloudConfig, Config, LLMConfig
    from voiceio.llm import LLMProcessor
    from voiceio.postcorrect import PostCorrector
    said, flipped = "I don't think we should ship this on Friday", "I think we should ship this on Friday."
    monkeypatch.setattr(llm_api, "chat", lambda *a, **k: flipped)
    cfg = Config(cloud=CloudConfig(base_url="http://localhost:1/v1"))
    cfg.postcorrect.enabled, cfg.postcorrect.mode = True, "ramble"
    assert PostCorrector(cfg).correct(said) == said
    assert LLMProcessor(LLMConfig(mode="ramble")).process(said) == said
