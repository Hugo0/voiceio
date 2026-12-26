"""Word frequency lookup for identifying uncommon words in dictation."""
from __future__ import annotations

import re

from wordfreq import zipf_frequency

# Zipf frequency threshold: words at or above this are considered "known".
# zipf 2.0 ≈ top ~30K words. Real Whisper errors score 0.0.
_ZIPF_KNOWN_THRESHOLD = 2.0

# Zipf frequency for "common" words (top ~5K). Used by vocab suggest to find
# plausible corrections — only common words are suggested as replacements.
_ZIPF_COMMON_THRESHOLD = 3.5

# Common contractions — wordfreq doesn't always score these well
_CONTRACTIONS = frozenset({
    "i'm", "i've", "i'll", "i'd",
    "we're", "we've", "we'll", "we'd",
    "you're", "you've", "you'll", "you'd",
    "they're", "they've", "they'll", "they'd",
    "he's", "he'd", "he'll",
    "she's", "she'd", "she'll",
    "it's", "it'll",
    "that's", "that'll", "that'd",
    "there's", "there'll", "there'd",
    "here's",
    "what's", "what're", "what'll", "what'd",
    "who's", "who're", "who'll", "who'd",
    "where's", "where'd",
    "when's", "when'd",
    "why's", "why'd",
    "how's", "how'd",
    "isn't", "aren't", "wasn't", "weren't",
    "don't", "doesn't", "didn't",
    "won't", "wouldn't", "couldn't", "shouldn't",
    "can't", "cannot", "couldn't",
    "haven't", "hasn't", "hadn't",
    "let's",
    "ain't",
})


def _zipf(word: str, language: str) -> float:
    """Zipf frequency, 0.0 for a language wordfreq has no list for. "auto"
    (detect per dictation) has no single list either: score it as English,
    which is where the jargon in a vocabulary list usually comes from."""
    if language in ("", "auto"):
        language = "en"
    try:
        return zipf_frequency(word.lower(), language)
    except LookupError:
        return 0.0


def zipf(word: str, language: str) -> float | None:
    """Zipf frequency (0.0: not in the list), or None when there is no word
    list to judge by: an unlisted language, or "auto"."""
    try:
        return zipf_frequency(word.lower(), language) if language not in ("", "auto") else None
    except LookupError:
        return None


_LETTERS = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?")


def reads_as_english(text: str) -> bool:
    """For the language "auto": are most words everyday English? Of six-word
    pieces of 23 other languages 6 % pass, of English 99 %."""
    words = _words(text)
    return not words or sum(_zipf(w, "en") >= 3.5 for w in words) >= 0.6 * len(words)


# English commands and numbers that are everyday words elsewhere: "ten dom" is
# "this house" in Polish, "eleven" "the pupil" in Swedish, "colon" the bowel.
_ALSO_A_WORD_IN = {
    "ten": ("pl", "cs", "sk", "nl", "es"), "eleven": ("sv", "da", "nb"), "period": ("sv", "sh", "sl"),
    "comma": ("it",), "colon": ("fr", "es", "it", "ro"),
}


_ITS_OWN = 2    # "il", "jest", "går"; "Sam", "Luca" and "men" are 1 to 2 more common elsewhere


def is_the_english_word(word: str, text: str, language: str) -> bool:
    """Is `word` in `text` the English one? For "auto" the words around it
    decide: English, unless they are as common in a language that has it too
    and one of them is clearly its own. ("Ten model to hit" stays English:
    every word of it is.)"""
    if language not in ("", "auto"):
        return language == "en"
    rest = [w for w in _words(text) if w != word]
    if not rest or word not in _ALSO_A_WORD_IN:
        return True
    here = _everyday(rest, "en")
    for lang in _ALSO_A_WORD_IN[word]:
        there = _everyday(rest, lang)
        if sum(there) >= sum(here) - 0.5 * len(rest) and any(
                t >= h + _ITS_OWN for t, h in zip(there, here)):
            return False
    return True


def reads_as_french(text: str) -> bool:
    words = _words(text)
    french = sum(_everyday(words, "fr"))
    return bool(words) and all(french > sum(_everyday(words, other)) + 0.3 * len(words)
                               for other in ("en", "es", "de", "it", "pt", "nl", "sv"))


def mostly_words_of(language: str, text: str) -> bool:
    words = _words(text)
    return sum(z >= 3 for z in _everyday(words, language)) >= 0.7 * len(words)


def _words(text: str) -> list[str]:
    return _LETTERS.findall(text.replace("\u2019", "'").lower())


def _everyday(words: list[str], language: str) -> list[float]:
    """How common each word is, by the small lists: 5 MB each in memory, not 40."""
    return [zipf_frequency(w, language, wordlist="small") for w in words]


def is_common(word: str, language: str = "en", threshold: float = _ZIPF_COMMON_THRESHOLD) -> bool:
    """Check if a word is common (high frequency). Used for suggesting corrections."""
    return _zipf(word, language) >= threshold


def rank(word: str, language: str = "en") -> int | None:
    """Get approximate frequency rank. None if not found."""
    z = _zipf(word, language)
    if z == 0.0:
        return None
    # Convert zipf to approximate rank (higher zipf = lower rank number)
    # zipf 7 ≈ rank 1, zipf 3 ≈ rank 5000
    return max(0, int(10 ** (7.5 - z)))


def is_known(word: str, language: str = "en") -> bool:
    """Check if a word is recognized in the language."""
    wl = word.lower()
    if wl in _CONTRACTIONS:
        return True
    return _zipf(wl, language) >= _ZIPF_KNOWN_THRESHOLD


def extract_words(text: str) -> list[str]:
    """Extract individual words from text, stripping punctuation."""
    return re.findall(r"[a-zA-Z\u00C0-\u04FF']+", text.lower())


def levenshtein(a: str, b: str, limit: int | None = None) -> int:
    """Edit distance between two strings. With `limit`, gives up as soon as
    the distance must exceed it and returns limit + 1 — most pairs are far
    apart, so a nearest-word search is many times faster."""
    if len(a) < len(b):
        a, b = b, a
    if limit is not None and len(a) - len(b) > limit:
        return limit + 1
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        curr = [i + 1]
        for j, cb in enumerate(b):
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + (ca != cb)))
        if limit is not None and min(curr) > limit:
            return limit + 1
        prev = curr
    return prev[-1]
