"""Repetition loops: an autoregressive decoder that says one phrase over and over.

Greedy decoding has no way out of a loop once a phrase makes itself the likeliest
next one: it runs to the length limit, and what was said after it is lost.
`stuck` sees it in the tokens while they are made, so that the decoder can stop
and try again; `collapse_loops` takes what is left of one out of the text.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

# A phrase of three words or more is a loop from the third time in a row, as in
# learn.metrics.count_repetitions. One or two words ("no, no, no", "ha ha ha")
# and digits are said more often than that.
_PHRASE_WORDS = 3
_PHRASE_REPS = 3
_SHORT_REPS = 12
_MAX_PERIOD = 40

# A loop that varies ("and the number 4 and the 4 and the number 4") has no
# period, but hardly any different words either: 40 words of prose have over 20.
# Directions ("turn left, go straight, turn right") have as few, so this needs a
# decoder that was seen to be stuck.
_WINDOW = 40
_WINDOW_DISTINCT = 8

# The same over tokens, while decoding. Later than for the text: stopping costs
# the rest of the audio a second decode.
_TOKEN_REPS = 4
_TOKEN_SPAN = 32
_TOKEN_MAX_PERIOD = 64
_TOKEN_WINDOW = 64
_TOKEN_DISTINCT = 8
TOKENS_SEEN = _TOKEN_REPS * _TOKEN_MAX_PERIOD   # `stuck` looks no further back

# Written without spaces: every character counts as (half) a word.
_CJK = "\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
_UNIT = re.compile(rf"[{_CJK}]|[^\s{_CJK}]+")
_IS_CJK = re.compile(rf"[{_CJK}]")
_EDGES = re.compile(r"^(?:(?![-+−±$€£¥]\d)\W)+|\W+$")      # "-5" is not "+5"


def stuck(ids: Sequence[int]) -> bool:
    """Whether the token sequence `ids` ends in a repetition loop."""
    tail = ids[-_TOKEN_WINDOW:]
    if len(tail) == _TOKEN_WINDOW and len(set(tail)) <= _TOKEN_DISTINCT:
        return True
    for period in range(1, _TOKEN_MAX_PERIOD + 1):
        span = max(_TOKEN_REPS * period, _TOKEN_SPAN)
        if span > len(ids):
            break
        if ids[-1] == ids[-1 - period] and ids[-span:-period] == ids[len(ids) - span + period:]:
            return True
    return False


def _units(text: str) -> tuple[list[str], list[int]]:
    """The words of `text`, normalized, and where each starts. Punctuation on
    its own goes with the word before it."""
    words, starts = [], []
    for m in _UNIT.finditer(text):
        if word := _EDGES.sub("", m.group()).lower():
            words.append(word)
            starts.append(m.start())
    return words, starts


def _cut(text: str, starts: list[int], drops: list[tuple[int, int]]) -> str:
    """`text` without the units [a, b) of each of `drops` (in order)."""
    out, at = [], 0
    for a, b in drops:
        out.append(text[at:starts[a]])
        at = starts[b] if b < len(starts) else len(text)
    out.append(text[at:])
    return "".join(out).rstrip()


def _reps_allowed(phrase: list[str]) -> int:
    if not any(c.isalpha() for w in phrase for c in w):
        return _SHORT_REPS      # digits read out, a list of numbers
    size = sum(0.5 if _IS_CJK.match(w) else 1 for w in phrase)
    return _PHRASE_REPS if size >= _PHRASE_WORDS else _SHORT_REPS


def _varied(words: list[str]) -> list[tuple[int, int]]:
    """Loops without a fixed period: what follows the first round of each."""
    drops = []
    i, n = 0, len(words)
    while i + _WINDOW <= n:
        end = i
        while end + _WINDOW <= n and _few_words(words[end:end + _WINDOW]):
            end += 1
        if end == i:
            i += 1
            continue
        end += _WINDOW - 1
        # The window reaches into the speech around the loop: only what lies
        # between the first and the last repeated three words goes.
        seen: set[tuple[str, ...]] = set()
        repeated = []
        for k in range(i, end - 2):
            gram = tuple(words[k:k + 3])
            if gram in seen:
                repeated.append(k)
            seen.add(gram)
        if repeated:
            drops.append((repeated[0], repeated[-1] + 3))
        i = end
    return drops


def _few_words(window: list[str]) -> bool:
    # Digits read out one by one are few different "words" too.
    return (len(set(window)) <= _WINDOW_DISTINCT
            and 2 * sum(any(c.isdigit() for c in w) for w in window) <= len(window))


def _periodic(words: list[str]) -> list[tuple[int, int]]:
    """Every copy but the first of each phrase said too often in a row."""
    drops = []
    i, n = 0, len(words)
    while i < n:
        for period in range(1, min(_MAX_PERIOD, (n - i) // _PHRASE_REPS) + 1):
            if words[i] != words[i + period]:
                continue
            phrase = words[i:i + period]
            reps, j = 1, i + period
            while words[j:j + period] == phrase:
                reps += 1
                j += period
            if reps >= _reps_allowed(phrase):
                if words[j:] == phrase[:n - j]:     # cut off in the middle of a copy
                    j = n
                drops.append((i + period, j))
                i = j
                break
        else:
            i += 1
    return drops


def collapse_loops(text: str, *, was_stuck: bool = False) -> str:
    """`text` with each repetition loop reduced to its first round.

    Emphasis ("No. No. No."), "had had", a phrase said twice, lists and digits
    stay as they are. `was_stuck`: the decoder never got out of a loop, so one
    that varies goes too."""
    for find in (_varied, _periodic) if was_stuck else (_periodic,):
        words, starts = _units(text)
        if drops := find(words):
            text = _cut(text, starts, drops)
    return text
