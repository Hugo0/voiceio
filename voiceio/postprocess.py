"""Rule-based text cleanup for Whisper output. Near-zero latency."""
from __future__ import annotations

import re

from voiceio import addresses

# Languages that don't use letter casing
_NO_CASE_LANGUAGES = frozenset({"zh", "ja", "ko", "ar", "he", "th", "hi", "bn", "ka", "my"})

# Filler SOUNDS only — tokens with no lexical meaning, so deleting them can
# never change meaning. Deliberately conservative because this runs on every
# user's speech:
#   * CASE-SENSITIVE (no IGNORECASE): all-caps abbreviations that look like
#     fillers are real words and must survive — "ER" (emergency room), "UM"
#     (University of Michigan), "HM". We match lowercase and Title-case forms
#     ("um", "Um") — Whisper's filler spellings — but never all-caps.
#   * Excluded entirely: "er"/"erm" ("ER"/"Er"=erbium), "mm" (millimetres),
#     "ah" (interjection), bare "hm" (hectometre — require "hmm", 2+ m's).
#   * Surrounding whitespace is horizontal-only ([^\S\n]) so a filler on its
#     own line doesn't swallow the paragraph/list break around it.
# Word repetitions ("had had" is valid English) and filler "like"/"you know"
# need judgment and are left to the LLM layer. Order matters: multi-token
# "uh-huh" and "mm-hmm" (Parakeet invents "Mm-hmm." on a clip's quiet tail)
# before the bare forms. Never a piece of a hyphenated word: that left "Mm-.".
# "um" is a filler in English only: "um neun" is "at nine" in German, "um carro"
# a car in Portuguese (_um_is_a_word). "umm" is one everywhere.
_FILLER = r"(?<!-)\b(?:[Uu]h[-\s]?huh|[Mm]m-?[Hh]m+|[Mm]hm|[Uu]h+m*|[Uu]m+|[Hh]m{2,})\b(?!-)"
# A run of fillers and the comma/space around it; the lowercase letter after it, when
# it opened a sentence, gets capitalized ("those. Um so I" -> "those. So I"),
# or the sentence end before it would read as a false stop and become a comma.
_FILLER_RE = re.compile(
    rf"(?:[^\S\n]*,?[^\S\n]*{_FILLER})+[^\S\n]*,?[^\S\n]*(?P<next>[a-z\u00E0-\u00FF])?",
)
# A filler that is a sentence of its own ("them. Um. So", Parakeet's habit):
# it goes with its full stop, or "them.. So" is left behind.
# A run of them ("Mm-hmm. Mm-hmm.") goes whole. The sentence end before the run
# is looked behind, not consumed, so the next filler still has one to follow.
_FILLER_SENTENCE_RE = re.compile(
    rf"(?:^|(?<=[.?!]))[^\S\n]*(?:{_FILLER}[^\S\n]*[.?!](?=\s|$)[^\S\n]*)+"
)
_FILLER_NOT_UM_RE, _FILLER_SENTENCE_NOT_UM_RE = (
    re.compile(r.pattern.replace("[Uu]m+", "[Uu]mm+")) for r in (_FILLER_RE, _FILLER_SENTENCE_RE))
_UM_LANGUAGES = frozenset({"de", "pt", "lb", "is", "fo", "hr", "bs", "sr", "sl", "cs", "sk"})   # Slavic: "mind"
# A word (2+ letters, not part of a dotted name or an ellipsis) ending in "."
# and followed by a lowercase word: a segment boundary, not a sentence end.
_SEGMENT_STOP_RE = re.compile(r"(?<![.\w])([A-Za-zÀ-ɏ]{2,})\.(\s+)(?=[a-zà-ÿ])")
_SMALL_AFTER_STOP_RE = re.compile(r"\.\s+[a-zà-ÿ]")
_ABBREVIATIONS = frozenset({
    "etc", "vs", "approx", "cf", "al", "mr", "mrs", "ms", "dr", "st", "jr", "sr",
    "inc", "ltd", "co", "fig", "eq", "vol", "no", "pp", "ca", "min", "max", "sec",
})
# Elsewhere "3." is "3rd", and no list of abbreviations is ever complete ("np.",
# "usw.", "esim."), but they are short: only after a longer word is a "." before
# a lowercase word taken for a segment's end.
_LONGER_THAN_ABBREVIATIONS = 6


def _not_an_ending(word: str) -> bool:
    """The word before a "." is an abbreviation or a dotted name, not a
    sentence's last word."""
    return "." in word or word.lower() in _ABBREVIATIONS


def _is_command(text: str) -> bool:
    from voiceio.style import is_command    # loads this module in turn
    return is_command(text)


def is_english(text: str, language: str) -> bool:
    """Do the rules made for English apply to it?"""
    if language not in ("", "auto"):
        return language == "en"
    from voiceio.wordfreq import reads_as_english   # its word list loads slowly
    return reads_as_english(text)


def _keeps_space_before_marks(text: str, language: str) -> bool:
    """"Ça va ?" is right in French."""
    if language in ("", "auto") and re.search(r"\s[?!:;]", text):
        from voiceio.wordfreq import reads_as_french
        return reads_as_french(text)
    return language == "fr"


def close_up(text: str, language: str, space: str = r"\s") -> str:
    """No space before a punctuation mark, except where the language has one."""
    marks = "," if _keeps_space_before_marks(text, language) else ",;:?!"
    # Not before ".env", "./src" or "../x": their dot begins a name.
    return re.sub(rf"{space}+([{marks}]|\.(?![\w/]|\./))", r"\1", text)


# A re-decode artifact is a whole duplicated sentence; require this many words
# so emphatic short repeats ("No. No.", "Stop. Stop.") are preserved.
_MIN_DEDUP_WORDS = 4


def _um_is_a_word(text: str, language: str) -> bool:
    """Judged by the text too: models that know many languages write German
    whatever the setting says."""
    if language in _UM_LANGUAGES:
        return True
    if language not in ("en", "auto", "") or not re.search(r"\b[Uu]m\b", text):
        return False
    from voiceio import guard
    rest = re.sub(r"\b[Uu]m\b", " ", text)
    likely, english = guard.language_of(rest, "auto"), guard.LANGUAGES["en"]
    if likely is not english:
        return True
    # "Um neun" gives nothing away, nor does "a" or "am", which others have too:
    # with no language set, it stays.
    shared = {"a", "am"}.union(*(guard.LANGUAGES[x].common for x in _UM_LANGUAGES if x in guard.LANGUAGES))
    return language != "en" and not re.search(r"\bI\b", rest) and not any(
        w in english.common - shared or w in english.fillers for w in re.findall(r"[a-z']+", rest.lower()))


def strip_disfluencies(text: str, language: str = "en") -> str:
    """Delete-only, meaning-safe disfluency cleanup (regex layer).

    Removes filler sounds (um, uh, er, …) and exact duplicate adjacent
    sentences (a Whisper re-decode artifact). Only ever deletes — never
    rephrases, reorders, or touches lexical words (beyond capitalizing the one
    that now opens a sentence) — so meaning is preserved by construction. The judgment cases (false starts, filler "like", word
    repetitions) are handled by the guarded LLM layer in postcorrect.
    """
    if not text:
        return text
    keep_um = _um_is_a_word(text, language)
    sentence, filler = ((_FILLER_SENTENCE_NOT_UM_RE, _FILLER_NOT_UM_RE) if keep_um
                        else (_FILLER_SENTENCE_RE, _FILLER_RE))
    text = sentence.sub(lambda m: " " if m.start() else "", text)
    text = filler.sub(_drop_filler, text)
    text = _dedup_adjacent_sentences(text)
    # Repair the debris the deletions leave, without crossing newlines (so
    # paragraph/list structure survives even when punctuation_cleanup is off).
    text = close_up(text, language, r"[^\S\n]")
    text = re.sub(r"[^\S\n]{2,}", " ", text)           # collapse runs of spaces
    return text.strip()


_QUOTES = "\"“”„«»‘’'"


def _means_something(m: re.Match) -> bool:
    """"She said “uh-huh”", "a song by Umm Kulthum"."""
    text, said = m.string, m.group()
    first = said.lstrip(" ,\t")
    before, after = text[:m.end() - len(first)], text[m.end():]
    if before[-1:] and before[-1:] in _QUOTES and after.lstrip(".,!?")[:1] and after.lstrip(".,!?")[0] in _QUOTES:
        return True
    return first[:3] == "Umm" and before.rstrip()[-1:].isalnum() and re.match(r"[A-Z][a-z]", after) is not None


def _drop_filler(m: re.Match) -> str:
    if _means_something(m):
        return m.group()
    nxt = m.group("next") or ""
    before = m.string[:m.start()].rstrip()
    if nxt and before and before[-1] in ".?!":
        nxt = nxt.upper()   # the filler opened the sentence: the next word does now
    return " " + nxt


def _dedup_adjacent_sentences(text: str) -> str:
    """Drop a sentence identical to the one immediately before it.

    Separators are captured and preserved on rejoin so paragraph/list breaks
    survive; only a full (>= _MIN_DEDUP_WORDS) verbatim repeat is removed.
    """
    tokens = re.split(r"((?<=[.?!])\s+)", text)  # [sent, sep, sent, sep, …]
    out: list[str] = []
    last_kept: str | None = None
    for i in range(0, len(tokens), 2):
        sentence = tokens[i]
        sep = tokens[i + 1] if i + 1 < len(tokens) else ""
        norm = sentence.strip().lower()
        if (last_kept is not None and norm == last_kept
                and len(sentence.split()) >= _MIN_DEDUP_WORDS):
            continue  # drop the duplicate sentence and its separator
        out.append(sentence)
        out.append(sep)
        last_kept = norm
    return "".join(out)


def cleanup(text: str, language: str = "en") -> str:
    """Clean up Whisper output. Idempotent — safe to run multiple times."""
    if not text:
        return text

    text, kept = addresses.hidden(text.strip())
    if not text:
        return text

    # Normalize multiple spaces to single
    text = re.sub(r" {2,}", " ", text)

    # Whisper ends a segment with "..." and opens the next with "..." when a
    # thought runs across them: one pause, not "......".
    text = re.sub(r"\.\.\.\s*\.\.\.\s*", "... ", text).rstrip()

    # Ensure space after ?/! before a letter. Not after ".": on real
    # dictation every "x.Y" was a domain, file or identifier ("claude.ai",
    # "roadmap.md", "Print.Observer"), never a missing sentence space.
    text = re.sub(r"([?!])([A-Za-z\u00C0-\u024F])", r"\1 \2", text)

    text = close_up(text, language)

    if language not in _NO_CASE_LANGUAGES:
        # Whisper closes every segment with "." even mid-sentence, and the next
        # segment then carries on in lowercase ("a bit bigger. and remove the
        # latch"): on real dictation that was 1 in 4 notes. A lowercase
        # continuation means the sentence did not end, so it gets a comma —
        # before the capitalization below would make the false stop permanent.
        in_english = not _SMALL_AFTER_STOP_RE.search(text) or is_english(text, language)
        text = _SEGMENT_STOP_RE.sub(
            lambda m: m.group(0) if m.group(1).lower() in _ABBREVIATIONS
            or not in_english and len(m.group(1)) < _LONGER_THAN_ABBREVIATIONS
            else m.group(1) + "," + m.group(2),
            text,
        )

        # Capitalize first character ("ijs" is one letter less in Dutch: "IJs"),
        # but a command the model wrote as one stays one: "cd voiceio"
        if text[0].islower() and not _is_command(text):
            first = 2 if language == "nl" and text.startswith("ij") else 1
            text = text[:first].upper() + text[first:]

        # Capitalize after sentence-ending punctuation (an ellipsis is a
        # pause, not an ending, and so is the dot of "etc.", "e.g." or a name
        # like "hugo0.com"). Outside English the models' own capitals are the
        # better guide: "3. května" is a date.
        text = re.sub(
            r"(\S*)(?<!\.\.)([.?!]\s+)([a-z\u00E0-\u00FF])",
            lambda m: m.group(0) if m.group(2)[0] == "." and (not in_english or _not_an_ending(m.group(1)))
            else m.group(1) + m.group(2) + m.group(3).upper(),
            text,
        )

    return addresses.shown(text, kept)
