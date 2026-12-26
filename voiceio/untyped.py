"""Texts that did not (all) reach the app, until `voiceio paste-last` types them.

The notification about such a text promises that. In memory only: the history
file may not have them (it is off, or the disk is full).
"""
from __future__ import annotations

import threading
import time

# How long texts that were not typed are what paste-last types.
KEEP_SECS = 600.0

Spoken = tuple[float, int]      # when a text was spoken: see spool.spoken


class Untyped:
    """What paste-last types before it looks in the history."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.texts: dict[Spoken, str] = {}
        self.kept_at = 0.0
        # What paste-last typed of them: a recovery that brings all of it says so.
        self.pasted: set[Spoken] = set()
        # The last one, if a password field refused it: perhaps a password, so
        # never typed together with others. Until the next dictation.
        self.refused = ""
        # One was not typed because the session was locked or left, and the user
        # is not told yet. The second: its start was typed.
        self.withheld = self.withheld_part = False

    def keep(self, spoken: Spoken, text: str) -> None:
        with self._lock:
            self.refused = ""
            self.texts[spoken] = text
            self.kept_at = time.monotonic()

    def refuse(self, text: str) -> None:
        with self._lock:
            self.refused = text

    def drop(self, spoken: Spoken) -> None:
        with self._lock:
            self.texts.pop(spoken, None)

    def withhold(self, part: bool) -> None:
        with self._lock:
            self.withheld, self.withheld_part = True, self.withheld_part or part

    def tell(self) -> bool | None:
        """The user is told of the withheld ones now. Whether the start of one
        was typed; None when there is nothing to tell."""
        with self._lock:
            part = self.withheld_part if self.withheld else None
            self.withheld = self.withheld_part = False
            return part

    def waiting(self) -> tuple[str, dict[Spoken, str]]:
        """What to type now, and the entries it consists of (none for a refused
        text). ("", {}) when all were typed."""
        with self._lock:
            if self.refused:
                return self.refused, {}
            texts = dict(self.texts)
        return "\n\n".join(texts[k] for k in sorted(texts)), texts

    def was_pasted(self, text: str, texts: dict[Spoken, str]) -> None:
        """paste-last typed this answer of `waiting`."""
        with self._lock:
            if self.refused == text:
                self.refused = ""
            if texts:
                self.withheld = self.withheld_part = False
                self.pasted.update(texts)
            for spoken, typed in texts.items():
                if self.texts.get(spoken) == typed:     # else: recovered in full since
                    del self.texts[spoken]

    def another_was_typed(self) -> None:
        """A later dictation reached its app. Some time after the last untyped
        one, it takes their place: it is the "last" one then."""
        with self._lock:
            if not self.withheld and time.monotonic() - self.kept_at > KEEP_SECS:
                self.texts.clear()
