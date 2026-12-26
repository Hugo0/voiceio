"""Web addresses, e-mail addresses and file paths in a text: nothing in them
is a word to correct, respell, capitalize or space."""
from __future__ import annotations

import re

_MAYBE = re.compile(r"[@/\\]|www\.", re.I)
_TOKEN = re.compile(r"[^\s<>\"“”„«»()\[\]{}、。，！？；：「」]+")
_ADDRESS = re.compile(
    r"\w@\w"                        # name@host
    r"|^\w[\w+.-]*://\S|^www\.\w"
    r"|^(?:~|\.{1,2})?/[\w.~-]"     # /etc, ~/x, ./x, ../x
    r"|^[a-z]:\\|\\\w+\\"
    r"|/.*/|/.*\.\w+$",             # a/b/c, src/main.py; not "and/or"
    re.I)


def spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each, without the punctuation that follows it."""
    if not _MAYBE.search(text):
        return []
    found = []
    for m in _TOKEN.finditer(text):
        token = m.group().rstrip(".,;:!?'’")
        if _ADDRESS.search(token):
            found.append((m.start(), m.start() + len(token)))
    return found


def inside(where: list[tuple[int, int]], start: int, end: int) -> bool:
    """Is start:end a part of one of them (and not all of it)?"""
    return any(a <= start and end <= b and (a, b) != (start, end) for a, b in where)
