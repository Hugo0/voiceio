"""What a streaming session has put on screen, and how to change it.

Text reaches the focused app one of two ways. An IBus typer shows a preedit
(an underlined preview the app can't see yet) and commits once; the session
just replaces the preview. A keystroke typer has already typed every word it
showed, so a revision must be applied as an edit: delete back to the first
difference and type the rest again. At 5-10 ms a key that was most of the wait
after stop (300-600 keys for a 40 s dictation), so while the user speaks only
words that two drafts in a row agree on are typed (the last one or two of a
draft are guesses: "the manner of light", then "of life"), and one that
changes later is corrected at once, while it is still near the end.
"""
from __future__ import annotations

import functools
import logging
import re
import time
import unicodedata
from typing import TYPE_CHECKING

from voiceio.hotkeys import activity
from voiceio.privacy import describe_transcript
from voiceio.typers.base import KeystrokeTyper, StreamingTyper

if TYPE_CHECKING:
    from voiceio.typers.base import TyperBackend

log = logging.getLogger(__name__)
DELETE_SETTLE_SECS = 0.05  # delay between delete and type for ydotool reliability
# The most a correction deletes while the user speaks. Focus is known by
# window, not by pane or text field, so as little as pays off: over 120
# recorded dictations, 40 left up to five times the keys for after stop at
# the 90th percentile, 160 saved little more.
MAX_DRAFT_DELETE = 80
# BackSpaces between two looks at which window has focus.
DELETE_PIECE = 20


def _common_prefix_len(a: str, b: str) -> int:
    """Length of the longest common prefix between two strings."""
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit


_ZWJ = "\u200d"


def _extends(ch: str) -> bool:
    """Whether `ch` belongs to the grapheme before it (no boundary before
    it): combining marks, variation selectors, emoji skin-tone modifiers,
    emoji tag characters, ZWJ."""
    o = ord(ch)
    return (ch == _ZWJ or unicodedata.category(ch) in ("Mn", "Me", "Mc")
            or 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF
            or 0x1F3FB <= o <= 0x1F3FF or 0xE0020 <= o <= 0xE007F)


def _is_regional(ch: str) -> bool:
    return 0x1F1E6 <= ord(ch) <= 0x1F1FF


def _boundaries(text: str) -> list[int]:
    """Code-point offsets where a grapheme cluster starts, plus len(text).

    What one BackSpace removes in an editor: a letter with its combining
    accents, an emoji with its skin tone or ZWJ-joined parts, a flag (two
    regional indicators), CR LF. An approximation of UAX #29 that covers
    those; anything else is one code point per cluster."""
    out: list[int] = []
    i, n = 0, len(text)
    while i < n:
        out.append(i)
        ch = text[i]
        i += 1
        if ch == "\r" and i < n and text[i] == "\n":
            i += 1
            continue
        if _is_regional(ch) and i < n and _is_regional(text[i]):
            i += 1
        while i < n:
            if _extends(text[i]):
                joined = text[i] == _ZWJ
                i += 1
                if joined and i < n:
                    i += 1   # the emoji the ZWJ joins on
                continue
            break
    out.append(n)
    return out


def grapheme_len(text: str) -> int:
    """How many BackSpaces delete `text` (see _boundaries)."""
    return len(_boundaries(text)) - 1 if text else 0


def _grapheme_prefix_len(a: str, b: str) -> int:
    """Longest common prefix of `a` and `b` that ends on a grapheme
    boundary of both: never keep half of a cluster (an "e" whose accent
    the final pass changed) and retype the rest of it."""
    limit = _common_prefix_len(a, b)
    ok = set(_boundaries(a)) & set(_boundaries(b))
    while limit > 0 and limit not in ok:
        limit -= 1
    return limit


def _clean_word(w: str) -> str:
    """Strip punctuation for fuzzy word matching."""
    return re.sub(r'[^\w]', '', w).lower()


def _word_match_len(old_words: list[str], new_words: list[str]) -> int:
    """Count matching leading words, ignoring punctuation/case."""
    count = 0
    for o, n in zip(old_words, new_words):
        if _clean_word(o) == _clean_word(n):
            count += 1
        else:
            break
    return count


_UNSET = object()


def _default_focus_probe() -> str | None:
    from voiceio import focus
    return focus.focused_identity()


class TypedText:
    """The text a session has shown through `typer`.

    A keystroke typer edits blind: a BackSpace lands in whatever window has
    focus now. So the window that had focus when the first word was typed
    is remembered (where the session can tell, see focus.focused_identity),
    and an edit that deletes is only sent while that window still has
    focus. Once focus moved, or can no longer be told, or the user pressed a
    key of their own (where voiceio can see that), what is already typed is
    left as is: only words past it are typed. After a typer call that failed
    halfway (how much reached the screen is unknown), nothing more is typed.
    """

    def __init__(self, typer: TyperBackend, focus_probe=None, *, hold: bool = False):
        self.typer = typer
        self.text = ""
        self.latest = ""           # the last text given, typed in full or not
        # With `hold`, a keystroke typer types nothing before the final text,
        # which would delete too much of it.
        self._hold = hold and not isinstance(typer, StreamingTyper)
        self._probe = focus_probe or _default_focus_probe
        self._target = _UNSET      # focus identity when text was first typed
        self._since = 0.0          # when text was first typed (time.monotonic)
        self._unsafe = False       # deleting could hit text that is not ours
        self.uncertain = False     # a typer call failed: how much arrived is unknown
        self.incomplete = False    # words were deleted that could not be typed again

    # ── where the keystrokes go ─────────────────────────────────────────

    def _note_target(self) -> None:
        """Before typing into an empty display: remember where it goes."""
        if self.text:
            return
        try:
            self._target = self._probe()
        except Exception:  # noqa: BLE001 — unknown focus: no protection
            log.debug("Focus probe failed", exc_info=True)
            self._target = None
        self._since = time.monotonic()
        self._unsafe = False

    def _check_target(self) -> None:
        """Latch unsafe once focus is not where our text was typed."""
        if self._unsafe or self._target is _UNSET or self._target is None:
            return
        try:
            now = self._probe()
        except Exception:  # noqa: BLE001
            now = None
        if now != self._target:
            self._unsafe = True
            log.info("Focus moved since the dictation was typed: "
                     "text already typed is left as is, no corrections")

    def may_delete(self) -> bool:
        """Whether a BackSpace now lands on the text this display typed."""
        self._check_target()
        # After the look at focus, which can take a while.
        typed = activity.typed_since(self._since)
        if typed and not self._unsafe:
            self._unsafe = True
            log.info("The user typed during the dictation: "
                     "text already typed is left as is, no corrections")
        return not self._unsafe and typed is False

    def _type(self, text: str) -> None:
        if not self.text:
            self._note_target()
        else:
            self._check_target()
        try:
            self.typer.type_text(text)
        except Exception:
            # Some of it may be on screen: nothing to delete safely anymore.
            self._unsafe = self.uncertain = True
            raise

    def _delete(self, n: int) -> bool:
        """Delete the last `n` code points of the text (a grapheme boundary):
        one BackSpace per grapheme cluster, not per code point.

        In pieces, each only while our window has focus: waiting for a held
        key, and the deleting itself, give the user time to change windows.
        False when that stopped it; `text` is what is left then."""
        end = len(self.text) - n
        delete = self.typer.delete_chars
        if isinstance(self.typer, KeystrokeTyper):
            self.typer.wait_ready()     # once, and before the first look at focus
            delete = functools.partial(delete, waited=True)
        starts = _boundaries(self.text[end:])[:-1]
        while starts:
            if not self.may_delete():
                self.incomplete = self.incomplete or len(self.text) < end + n
                return False
            piece = starts[-DELETE_PIECE:]
            try:
                delete(len(piece))
            except Exception:
                self._unsafe = self.uncertain = True
                raise
            # Confirmed: those characters are gone, whatever fails next.
            self.text = self.text[:end + piece[0]]
            del starts[-DELETE_PIECE:]
        return True

    def _append_tail(self, new_text: str) -> None:
        """Non-destructive: type only the words of `new_text` past the
        ones already on screen (by count)."""
        old_words = self.text.split()
        new_words = new_text.split()
        if len(new_words) <= len(old_words):
            log.info("Leaving the typed text as is (%d chars), not corrected",
                     len(self.text))
            return
        tail = " ".join(new_words[len(old_words):])
        to_type = (" " + tail) if self.text else tail
        self._type(to_type)
        self.text += to_type
        log.info("Typed the new words only (%s), the rest left as typed",
                 describe_transcript(tail))

    # ── edits ───────────────────────────────────────────────────────────

    def commit_preview(self) -> None:
        """Commit the last draft — when the final pass yields nothing, so a
        decode timeout doesn't drop it: the preedit, or the words a keystroke
        typer still held back. Nothing typed is deleted for a draft, and
        nothing that may have arrived is typed again."""
        if self.text and isinstance(self.typer, StreamingTyper):
            log.warning("Final transcription empty; committing interim preedit text (%d chars)",
                        len(self.text))
            self.typer.commit_text(self.text)
        elif (len(self.latest) > len(self.text) and self.latest.startswith(self.text)
                and not self.uncertain):
            self._type(self.latest[len(self.text):])
            self.text = self.latest

    @property
    def best(self) -> str:
        """The fullest text known without a final pass, on screen or not."""
        return self.latest if len(self.latest) >= len(self.text) else self.text

    def clear(self) -> None:
        """Take back everything shown (a voice command discarded it)."""
        self.latest = ""
        if isinstance(self.typer, StreamingTyper):
            self.typer.clear_preedit()
        elif self.text:
            if not self._delete(len(self.text)):
                log.info("Not deleting the typed text (%d chars): focus moved",
                         len(self.text))
        self.text = ""

    def apply(self, new_text: str, final: bool = False) -> None:
        """Show `new_text` in place of what is on screen.

        With StreamingTyper (IBus): use preedit during streaming, commit on final.
        Without: the words two drafts agree on, char-level diff on final.
        """
        old, before = self.text, self.latest
        self.latest = new_text
        if self.uncertain:
            return      # typed again, the start of it could be there twice

        # Preedit path: trivial, just replace the preview text
        if isinstance(self.typer, StreamingTyper):
            if final:
                self.typer.commit_text(new_text)
                self.text = new_text
                log.debug("Preedit commit: %s", describe_transcript(new_text))
            elif new_text != old:
                self.typer.update_preedit(new_text)
                self.text = new_text
                log.debug("Preedit update: %s", describe_transcript(new_text))
            return

        if final:
            if new_text != old:
                self._final_correction(new_text)
            return
        if not self._hold:
            self._type_draft(self._sure(before, new_text))

    def _sure(self, before: str, draft: str) -> str:
        """The start of `draft` worth typing: whole words that the draft
        before it has too, punctuation and case included. Nothing past a line
        break, which can send a message. For the first words, all but the
        last one, so that something shows at once."""
        draft = draft.partition("\n")[0]
        ends = [m.end() for m in re.finditer(r"\S+", draft)]
        same = _common_prefix_len(before, draft)
        agreed = [e for e in ends if e <= same and not before[e:e + 1].strip()]
        if not self.text:
            agreed = max(agreed, ends[:-1], key=len)
        return draft[:agreed[-1]] if agreed else ""

    def _type_draft(self, sure: str) -> None:
        old = self.text
        if old.startswith(sure):
            return      # nothing new is sure: what is typed stays
        keep = _grapheme_prefix_len(old, sure)
        if keep == len(old):
            self._type(sure[keep:])
            self.text = sure
            log.debug("Appended: %s", describe_transcript(sure[keep:]))
        elif len(sure) >= len(old) and len(old) - keep <= MAX_DRAFT_DELETE and self._may_correct():
            if not self._delete(len(old) - keep):
                return
            time.sleep(DELETE_SETTLE_SECS)
            self._type(sure[keep:])
            self.text = sure
            log.debug("Corrected the last %d chars", len(old) - keep)
        else:
            # Append only: the words past the ones typed, if those still match
            # but for punctuation and case.
            old_words, words = old.split(), sure.split()
            if len(words) > len(old_words) == _word_match_len(old_words, words):
                tail = " " + " ".join(words[len(old_words):])
                self._type(tail)
                self.text = old + tail

    def _may_correct(self) -> bool:
        """Whether to delete while the user speaks, when they may click into
        another window at any moment: only where the session can tell which
        one has focus."""
        known = self._target is not _UNSET and self._target is not None
        return known and self.may_delete()

    def _final_correction(self, new_text: str) -> None:
        """Final pass: char-level diff to fix accumulated drift."""
        old = self.text
        prefix_len = _grapheme_prefix_len(old, new_text)
        to_delete = len(old) - prefix_len
        to_type = new_text[prefix_len:]

        if to_delete > 0:
            if not self.may_delete():
                self._append_tail(new_text)
                return
            log.debug("Final correction: delete %d, type %s", to_delete, describe_transcript(to_type))
            if not self._delete(to_delete):
                self._append_tail(new_text)
                return
            time.sleep(DELETE_SETTLE_SECS)
        if to_type:
            self._type(to_type)

        self.text = new_text
