"""Has the speaker finished, judged by the words before a pause?

The answer only decides how long the server waits before it ends a turn (see
conversation.py); it never changes the text. It reads what the decoder wrote,
before the text pipeline deletes the "um" that says more is coming.
"""
from __future__ import annotations

import re
from typing import Literal, NamedTuple

__all__ = ["Kind", "turn_kind"]

Kind = Literal["finished", "unclear", "trailing"]


class _Words(NamedTuple):
    joining: frozenset[str]     # more must follow
    determiners: frozenset[str]     # articles, "my", "your": a noun must follow
    hesitation: re.Pattern[str]


# A language without a list is always "unclear". Only words that hardly ever
# end a sentence belong here: not "so" ("I think so"), "though" or "at".
_WORDS = {
    "en": _Words(
        frozenset("and or but nor because if unless whereas although than".split()),
        frozenset("a an the my your".split()),
        re.compile(r"u+m+|u+h+m*|e+r+m*|h+m+|m{2,}"),
    ),
    # Written without its accent each of these joins; with it, it asks or
    # answers ("qué", "sí", "cómo") and may well be the last word.
    "es": _Words(
        frozenset("y e o u ni pero sino porque aunque que si como cuando".split()),
        frozenset("el la los las un una unos unas al del mi tu su".split()),
        re.compile(r"e+h+m*|e+m+|m{2,}|h+m+"),
    ),
}

_CLOSERS = "\"'”’»)]"
_TRAILING_OFF = (",", "-", "–", "—", "...", "…")


def turn_kind(text: str, language: str) -> Kind:
    """How sure it is that the speaker has finished, from the decoder's text."""
    words = _WORDS.get(re.split(r"[-_]", language.lower())[0])
    text = text.rstrip().rstrip(_CLOSERS)
    if words is None or not text:
        return "unclear"
    if text.endswith(_TRAILING_OFF):
        return "trailing"
    last = re.sub(r"^\W+|\W+$", "", text.split()[-1]).lower()
    if not last:
        return "unclear"
    ending = text[-1] if text[-1] in ".?!" else ""
    if last in words.joining or words.hesitation.fullmatch(last):
        return "unclear" if ending in ("?", "!") else "trailing"
    if last in words.determiners:
        return "unclear" if ending else "trailing"
    return "finished" if ending else "unclear"
