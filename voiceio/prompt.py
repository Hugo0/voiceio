"""Compose Whisper initial_prompt from vocabulary + recent transcript history."""
from __future__ import annotations

import collections
import threading

_ENDINGS = (".", "!", "?", "…", "。", "！", "？", "।")


class PromptBuilder:
    """Builds initial_prompt combining static vocabulary with recent history.

    Thread-safe: add_transcript() and build() can be called from different threads.
    """

    def __init__(
        self,
        vocabulary: str = "",
        # Whisper shares a 448-token budget between hotwords, initial_prompt
        # and OUTPUT; keep the prompt small (~75 tokens) so hotwords plus
        # prompt never crowd out the transcription itself.
        max_chars: int = 300,
        max_segments: int = 3,
    ):
        self._vocabulary = vocabulary
        self._max_chars = max_chars
        # (text, private)
        self._history: collections.deque[tuple[str, bool]] = collections.deque(maxlen=max_segments)
        self._shareable: collections.deque[str] = collections.deque(maxlen=max_segments)
        self._lock = threading.Lock()

    def add_transcript(self, text: str, *, private: bool = False) -> None:
        """Append a transcript segment to history. A private one primes only
        the speech decoder, on this computer; recent() leaves it out.

        Whisper writes the way its prompt is written: after a text without a
        full stop it drops them too, and that text becomes the next prompt.
        So only sentences prime it."""
        if not text:
            return
        with self._lock:
            if text.rstrip("\"')»”’ \n").endswith(_ENDINGS) and not text[0].islower():
                self._history.append((text, private))
            if not private:
                self._shareable.append(text)

    def build(self, *, private: bool = True) -> str | None:
        """Compose the full prompt. Returns None if empty. `private`: with the
        private ones, for a decoder on this computer."""
        with self._lock:
            history = [text for text, hidden in self._history if private or not hidden]
            parts: list[str] = []

            if self._vocabulary:
                parts.append(self._vocabulary)

            if history:
                history_text = " ".join(history)
                parts.append(history_text)

            if not parts:
                return None

            result = " | ".join(parts) if len(parts) > 1 else parts[0]

            # Truncate history from the front if over budget
            if len(result) > self._max_chars and history:
                vocab_budget = len(self._vocabulary) + 3 if self._vocabulary else 0  # " | "
                remaining = self._max_chars - vocab_budget
                history_text = " ".join(history)
                if remaining > 0 and len(history_text) > remaining:
                    history_text = history_text[-remaining:]
                    # Snap to word boundary
                    space = history_text.find(" ")
                    if space > 0:
                        history_text = history_text[space + 1:]

                if self._vocabulary and history_text:
                    result = self._vocabulary + " | " + history_text
                elif self._vocabulary:
                    result = self._vocabulary
                else:
                    result = history_text

            return result if result else None

    def recent(self, n: int = 3) -> list[str]:
        """Return up to the last ``n`` transcript segments that are not
        private (oldest first)."""
        with self._lock:
            return list(self._shareable)[-n:]

    def reset(self) -> None:
        """Clear history (vocabulary is preserved)."""
        with self._lock:
            self._history.clear()
            self._shareable.clear()
