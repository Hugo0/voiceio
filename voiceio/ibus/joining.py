"""Fit a dictation to the text it continues ([output] continue_sentence).

"Please send the" + "Report by Friday." needs a space, and "The" after "I
think that" a small letter. The text before the cursor comes from the app; it
is read here and nowhere else, and never kept, logged or sent anywhere.
"""
from __future__ import annotations

from voiceio import guard

# Characters of scripts that put spaces between words (Latin, Greek, Cyrillic).
_SPACED = 0x0590


def join(before: str, text: str, after: str = "", language: str = "auto") -> str:
    """`text` as it reads after `before`. When unsure, `text` as it is."""
    if not text or not before.strip() or before[-1] == "\n":
        return text
    last = before.rstrip()[-1]
    if last.isalnum() or last in ",;":
        text = _uncapitalized(text, language)
    word = before.split()[-1]
    touching = (before[-1].isalnum() or before[-1] in ".,;:!?)") and text[0].isalnum()
    # Not inside a word, nor in an address, a path, a number or an abbreviation
    if (touching and not after[:1].isalnum() and ord(before[-1]) < _SPACED and ord(text[0]) < _SPACED
            and not any(c in "/@\\_=.:" for c in word[:-1])
            and not (word[:-1].isdigit() and text[0].isdigit())):
        text = " " + text
    return text


def _uncapitalized(text: str, language: str) -> str:
    """Only a small word of the language loses its capital: any other may be a
    name. German writes some small words with one ("Sie")."""
    first = text.split(None, 1)[0].strip(".,;:!?")
    known = guard.language_of(text, language)
    if (first.istitle() and known in (guard.LANGUAGES["en"], guard.LANGUAGES["es"])
            and first.lower() in known.common and first.split("'")[0] != "I"):
        return text[0].lower() + text[1:]
    return text
