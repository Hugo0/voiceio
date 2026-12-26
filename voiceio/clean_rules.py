"""What the "clean" polish level deletes without a model.

Only what is certain from the words alone: a word or phrase said twice, a
cut-off word, "you know" between commas, and a number, day or name taken back
on the spot ("at 3, no wait, 4"). Everything that needs judgment is left for
the model stage. Rules only delete, and exist for English only; any other
language passes through untouched. guard.py reads the words, so a rule and the
guard agree on what a number, a name and a correction cue are.
"""
from __future__ import annotations

import logging
import re

from voiceio import guard

log = logging.getLogger(__name__)
_EN = guard.LANGUAGES["en"]

# Twice in a row these are always a stumble. Not "had had", "that that",
# "is is", "you you", "very very", "no no": all of those can be meant.
_STUMBLES = frozenset(
    "the a an i we they he she and but or to of for with from at if my our your their because when "
    "i'm we're could should would".split())
# How a repeated phrase of two or three words has to start, or it may be
# "step by step by step".
_PHRASE_STARTS = _STUMBLES - {"and", "or"} | frozenset(
    "you it this that these those his her its there there's is are was were it's that's in on do does "
    "did have has can let's what why how where who when if".split())
_PREPOSITIONS = frozenset("in on at to of for with from by about".split())
# "whatever it is it is", "if you can you can"
_CLAUSE_STARTS = frozenset("what whatever who whoever where wherever when whenever how however which as if "
                           "all more than".split())
# "I know I know nothing": the second one opens what is known.
_CLAUSE_VERBS = frozenset("know knew think thought hope hoped said say says believe guess feel felt wish see saw "
                          "hear heard mean suppose swear remember promise bet knows thinks hopes says believes "
                          "guesses feels wishes sees hears means supposes swears remembers promises bets believed "
                          "guessed meant supposed swore remembered promised".split())
_AFTER_TO_BE = frozenset("honest fair clear sure frank precise exact safe".split())
# After a subject: "Monday, I mean, Tuesday, is" has a comma too many.
_AUXILIARIES = frozenset("is isn't was wasn't are aren't were will won't would has had can can't could should "
                         "must may might does did works work".split())
_JOINERS = frozenset("and or by after to".split())
# What may follow a replaced number or day for it to be the whole replacement:
# "3, no wait, 4 people are coming" may not be about the same thing.
_AFTER = frozenset("in on at for with to and or but so because pm am a.m p.m o'clock by from if then please "
                   "today tomorrow percent".split())


def clean(text: str, language: str = "en") -> str:
    if guard.language_of(text, language) is not _EN:
        return text
    try:
        return "\n".join(_clean_line(line) for line in text.split("\n"))
    except Exception as e:  # noqa: BLE001 — a text the rules cannot read must not cost the dictation
        log.warning("clean rules failed (%s), text left as it was", type(e).__name__)
        return text


def _clean_line(line: str) -> str:
    raws = line.split()
    before = list(raws)
    for rule in (_take_back, _drop_asides, _drop_cut_offs, _drop_repeats):
        raws = rule(raws)
    return line if raws == before else " ".join(raws)


def _word(raw: str) -> str:
    return raw.lower().replace("’", "'").strip(".,;:!?\"'()")


def _pause(raw: str) -> bool:
    return raw[-1:] in ".,;:!?…"


def _stop(raw: str) -> bool:
    return raw[-1:] in ".!?…"


def _delete(raws: list[str], start: int, end: int) -> list[str]:
    """Without raws[start:end]. The word that now opens the sentence takes
    over the capital."""
    rest = raws[end:]
    if rest and raws[start][:1].isupper() and (start == 0 or _stop(raws[start - 1])):
        rest[0] = rest[0][:1].upper() + rest[0][1:]
    return raws[:start] + rest


def _take_back(raws: list[str]) -> list[str]:
    """"at 3, no wait, make it 4" -> "at 4"."""
    for _ in range(3):      # "3, no, 4, no wait, 5"
        found = _find_take_back(raws)
        if found is None:
            break
        start, end, comma = found
        if comma is not None:
            raws = [*raws[:comma], raws[comma][:-1], *raws[comma + 1:]]
        raws = _delete(raws, start, end)
    return raws


def _find_take_back(raws: list[str]) -> tuple[int, int, int | None] | None:
    """raws[start:end] was taken back; and where a comma now is one too many."""
    toks = guard.tokens(" ".join(raws))
    if len(toks) != len(raws):      # a lone dash: positions would not match
        return None
    words = [t.word for t in toks]
    cues = guard.cues_in(toks, _EN)
    facts = guard.facts_in(toks, _EN) if cues else []
    for cue in cues:
        apart = cue.start and toks[cue.start - 1].pause and toks[cue.end - 1].pause
        if not (cue.strong or apart):
            continue
        if words[cue.start] == "make" and cue.start and not toks[cue.start - 1].pause:
            continue                                        # "two and two make it four"
        old = [f for f in facts if f.end in (cue.start, cue.start - 1)][-1:]
        new = [f for f in facts if f.start >= cue.end][:1]
        if not old or not new or old[0].kind != new[0].kind:
            continue
        a, b = old[0], new[0]
        unit = words[a.end:cue.start]                       # "3 pm, no wait, 4 pm"
        again = words[cue.end:b.start]                      # "on Friday, sorry, on Monday"
        if unit and words[b.end:b.end + 1] != unit or again != words[a.start - len(again):a.start]:
            continue
        ends = b.end == len(toks) or toks[b.end - 1].pause
        if not (ends or unit or words[b.end] in _AFTER):
            continue
        if any(raws[i][-1:] in "?!" for i in range(a.start, cue.start)) \
                or toks[cue.start - 1].stop and not (ends and toks[b.end - 1].stop):
            continue                                        # a question and its answer
        if any(guard._is_negation(words[i], _EN) and not any(c.start <= i < c.end for c in cues)
               for i in range(max(0, a.start - 4), a.start)):
            continue
        near = [f for f in facts if f.kind == a.kind and f not in (a, b)
                and (a.start - 1 <= f.start < b.start or b.end <= f.start <= b.end + 2)]
        if near or a.kind == "name" and not cue.strong:     # "3 and 5, sorry, 4 and 6"
            continue
        subject = not a.start or words[a.start - 1] not in _PREPOSITIONS
        stray = subject and raws[b.end - 1].endswith(",") and b.end < len(words) and words[b.end] in _AUXILIARIES
        return a.start, b.start, b.end - 1 if stray else None
    return None


_KNOWN = re.compile(r"(?:[^\s,.!?]+ ){0,4}[^\s,.!?]+, (?:that|how|what|why|where|who|when|whether|which)\b", re.I)


def _drop_asides(raws: list[str]) -> list[str]:
    """", you know," and ", like," between commas; "I mean," to open a sentence."""
    i = 0
    while i < len(raws) - 1:
        opens = i == 0 or _stop(raws[i - 1])
        pair = (raws[i].lower(), raws[i + 1].lower())
        after_comma = not opens and raws[i - 1].endswith(",")
        size = 0
        if pair == ("you", "know,") and (opens or after_comma):
            size = 2
        elif raws[i].lower() == "like," and after_comma and _word(raws[i - 1]) in _EN.common:
            size = 1
        elif pair == ("i", "mean,") and opens:
            size = 2
        following = " ".join(raws[i + size:i + size + 4])
        if size and opens and pair[0] == "you" and _KNOWN.match(" ".join(raws[i + size:])):
            size = 0        # "You know, as I do, that this is wrong."
        # "had, like, 20 people" is about 20; "at 3. I mean, 4" takes 3 back
        if not size or len(following.split()) < 2 \
                or raws[i].lower() != "you" and guard.facts_in(guard.tokens(following), _EN):
            i += 1
            continue
        if after_comma and _word(raws[i - 1]) in _EN.common:
            raws = [*raws[:i - 1], raws[i - 1][:-1], *raws[i:]]
        raws = _delete(raws, i, i + size)
    return raws


def _drop_cut_offs(raws: list[str]) -> list[str]:
    """"I wan- want": the fragment goes when the next word completes it."""
    i = 0
    while i < len(raws) - 1:
        m = re.fullmatch(r"([^\W\d_]+)-,?", raws[i])
        if m and len(_word(raws[i + 1])) > len(m[1]) and _word(raws[i + 1]).startswith(m[1].lower()):
            raws = _delete(raws, i, i + 1)
        else:
            i += 1
    return raws


def _drop_repeats(raws: list[str]) -> list[str]:
    """The first of two identical runs, longest runs first."""
    words = [_word(r) for r in raws]
    for n in (6, 5, 4, 3, 2, 1):
        i = 0
        while i + 2 * n <= len(raws):
            if words[i] == words[i + n] and _stumbled(raws, i, n):
                raws = _delete(raws, i, i + n)
                del words[i:i + n]
            else:
                i += 1
    return raws


def _stumbled(raws: list[str], i: int, n: int) -> bool:
    words = [_word(r) for r in raws[i:i + 2 * n]]
    run = words[:n]
    if run != words[n:] or any(_pause(r) for r in raws[i:i + n - 1]) or raws[i + n - 1][-1:] in ".!?…;:":
        return False
    # "the A a": only a sentence start explains different capitals
    opens = i == 0 or _stop(raws[i - 1])
    if any(a[:1] != b[:1] and (k or not opens) for k, (a, b) in enumerate(zip(raws[i:i + n], raws[i + n:i + 2 * n]))):
        return False
    if n == 1:
        if run[0] not in _STUMBLES:
            return False
        previous = "" if opens else raws[i - 1]
        if _pause(raws[i]):     # "the problem with the, the main problem is": a new start
            return _word(previous) not in _PREPOSITIONS
        return not (run[0] == "i" and previous[:1].isupper())       # "World War I I think"
    if guard.facts_in(guard.tokens(" ".join(raws[i:i + n])), _EN):
        return False                                    # a phone number, "Monday to Monday to"
    if run == ["to", "have"] and not _pause(raws[i + 1]):       # "I used to have to have a permit"
        return False
    if n == 2 and run[1] in _CLAUSE_VERBS and (run[1] in ("know", "knew", "knows") or not _pause(raws[i + 1])):
        return False
    if run == ["to", "be"] and ({_word(r) for r in raws[i + 4:i + 5]} & _AFTER_TO_BE
                                or "to be" in " ".join(_word(r) for r in raws[:i])):
        return False
    if run[-1] in ("and", "or", "by") or run[-1] in _JOINERS and run[0] not in _PHRASE_STARTS:
        return False
    if run[-1] == "of" and not _pause(raws[i + n - 1]):       # "the best of the best of them"
        return False
    # "write a, write a letter": broken off before its noun
    return (n > 3 or run[0] in _PHRASE_STARTS or run[-1] in _STUMBLES) and not (
        _CLAUSE_STARTS & {_word(r) for r in raws[max(0, i - 4):i]})
