"""May this rewrite replace what was said?

One answer for every model that edits a dictation (`postcorrect`, `llm`), in
every mode. A number, a name, a weekday or a negation may go only when the
speaker took it back: a correction cue follows ("no wait", "sorry", "make it")
and then a replacement of the same kind, which survives. A new one is never
accepted. On top of that each mode limits how much may change at all.

A refused rewrite costs little (the text stays as recognised); a wrong one
accepted changes what the user said. So: when in doubt, refuse.
"""
from __future__ import annotations

import difflib
import functools
import re
from dataclasses import dataclass, field

from voiceio import numbers
from voiceio.llm_prompts import looks_like_refusal


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


def _phrases(text: str) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(p.split()) for p in text.split(", "))


@dataclass(frozen=True)
class Language:
    """What the guard knows of a language. An empty field switches off the
    rule that needs it; without cues, nothing counts as a self-correction."""
    common: frozenset[str] = frozenset()       # tells the language, and is never "content"
    negations: frozenset[str] = frozenset()
    fillers: frozenset[str] = frozenset()      # may go on their own
    filler_phrases: tuple = ()                 # may go as a whole
    strong_cues: tuple = ()                    # only ever said to take something back
    weak_cues: tuple = ()                      # also said for other reasons
    days: frozenset[str] = frozenset()
    months: frozenset[str] = frozenset()
    number_words: dict[str, int] = field(default_factory=dict)
    capital_is_name: bool = True               # not in German, where every noun has one

    @functools.cached_property
    def cues(self) -> dict[str, list]:
        """Cue phrases by their first word, longest first."""
        found: dict[str, list] = {}
        for phrase in sorted(self.strong_cues + self.weak_cues, key=len, reverse=True):
            found.setdefault(phrase[0], []).append(phrase)
        return found


LANGUAGES = {
    "en": Language(
        common=_words(
            "the a an to and of is that we i it you in on at for with this be are was were have has had "
            "do does did will would can could should must may might he she they me us him her them my our "
            "your his their its as by from or but if so then than there here what which who when where how "
            "why am been being let's lets it's that's i'm we're you're they're i'll we'll i'd i've we've "
            "about into up out some any all also too very"),
        negations=_words("no not never none nobody nothing neither nor without cannot unable nowhere"),
        # Discourse words included: that is what the clean prompt asks to cut.
        fillers=_words(
            "um uh er erm ah eh hmm mm like just actually basically literally really so yeah okay ok well "
            "now right you know i mean sort kind of or something whatever anyway anyways and but then hey "
            "wait alright"),
        filler_phrases=_phrases("all right, by the way, and so on"),
        strong_cues=_phrases("no wait, wait no, no sorry, sorry no, scratch that, correction, make it, make that"),
        weak_cues=_phrases("sorry, i mean, actually, or rather, rather, wait, no"),
        days=_words("monday tuesday wednesday thursday friday saturday sunday today tomorrow yesterday tonight"),
        months=_words("january february march april may june july august september october november december"),
    ),
    "es": Language(
        common=_words("el la los las un una unos unas de del que y a en es por para con se lo le al su mi tu "
                      "me te nos como más pero o si está son ha he muy ya yo"),
        negations=_words("no nunca nadie nada ni sin tampoco ningún ninguno ninguna jamás"),
        fillers=_words("eh este pues bueno vale mira entonces mm"),
        filler_phrases=_phrases("o sea, es decir"),
        strong_cues=_phrases("no espera, mejor dicho, quiero decir, corrijo"),
        weak_cues=_phrases("perdón, perdon, digo, espera, no"),
        days=_words("lunes martes miércoles jueves viernes sábado domingo hoy mañana ayer"),
        months=_words("enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre"),
        number_words=dict(zip(
            "dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince veinte treinta "
            "cuarenta cincuenta sesenta setenta ochenta noventa cien mil".split(),
            (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 1000))),
    ),
    "de": Language(
        common=_words("der die das den dem des ein eine einen einem einer und ist zu in im am an auf für mit "
                      "von vom zum zur wir ich du er sie es ihr uns mich mir dass wie aber oder wenn war hat "
                      "haben sind wird auch bei nach aus noch"),
        negations=_words("nicht nein nie niemals niemand nichts kein keine keinen keinem keiner keines ohne weder"),
        fillers=_words("äh ähm öh hm mm also halt sozusagen quasi ja naja tja"),
        strong_cues=_phrases("nein warte, besser gesagt, korrektur"),
        weak_cues=_phrases("nein, ich meine, quatsch, moment, sorry, entschuldigung, beziehungsweise"),
        days=_words("montag dienstag mittwoch donnerstag freitag samstag sonnabend sonntag heute morgen gestern"),
        months=_words("januar februar märz april mai juni juli august september oktober november dezember"),
        number_words=dict(zip(
            "zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn "
            "siebzehn achtzehn neunzehn zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig "
            "hundert tausend".split(),
            (*range(2, 21), 30, 40, 50, 60, 70, 80, 90, 100, 1000))),
        capital_is_name=False,
    ),
    # Known only so that "auto" does not take them for one of the above.
    "fr": Language(common=_words("le la les un une des de du et est que qui dans pour pas je il elle nous vous ce au avec sur sont")),
    "it": Language(common=_words("il lo la gli le un una di del della e è che non per con sono in si da ho ma questo")),
    "pt": Language(common=_words("o a os as um uma de do da e é que não para com em se no na por mais eu você")),
    "nl": Language(common=_words("de het een en van is dat niet in op te voor met zijn wij ik je hij maar aan er")),
}


def language_of(text: str, language: str) -> Language:
    """The tables for `language`; for "auto", the one its small words fit best."""
    if language != "auto":
        return LANGUAGES.get(language, Language())
    said = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())
    return max(LANGUAGES.values(), key=lambda known: sum(
        w in known.common or w in known.negations or w in known.days for w in said))


# ── reading a text ───────────────────────────────────────────────────────

_EDGES = ".,;:!?\"'()[]{}*_`„“”«»¿¡…-"
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_DIGITS = re.compile(r"\d+(?:[.,:]\d+)*")
_SCALES = {"k": 1000, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}
_COUNTED = _words("things points items options reasons topics steps questions tasks")


@dataclass(frozen=True)
class Token:
    word: str       # lowercase, no punctuation around it
    raw: str
    pause: bool     # punctuation follows
    stop: bool      # a sentence ends here


def tokens(text: str) -> list[Token]:
    out = []
    for line in re.sub(r"[ \t]*[—–][ \t]*", ", ", text.replace("’", "'")).splitlines():
        found = [(raw, raw.strip(_EDGES)) for raw in line.split() if raw.strip(_EDGES)]
        for i, (raw, word) in enumerate(found):
            last = i == len(found) - 1
            out.append(Token(word.lower(), word, last or raw[-1] in ".,;:!?…", last or raw[-1] in ".!?…"))
    return out


@dataclass(frozen=True)
class Fact:
    kind: str       # "number" | "name" | "day" | "month"
    value: str
    start: int
    end: int
    required: bool = True   # losing it is a loss ("one" and "second" are mostly not numbers)


def _digits(word: str) -> list[str]:
    found = []
    for m in _DIGITS.findall(word):
        if re.fullmatch(r"\d{1,3}(,\d{3})+", m):
            m = m.replace(",", "")
        found.append(m.removesuffix(":00"))
    return found


def _spoken_value(word: str) -> int | None:
    if word in numbers._ORDINAL_WORDS:
        return numbers._ORDINAL_WORDS[word][0]
    return numbers._ONES.get(word, numbers._SCALES.get(word))


def _number_facts(toks: list[Token], lang: Language) -> list[Fact]:
    english = lang is LANGUAGES["en"]
    facts: list[Fact] = []
    i = 0
    while i < len(toks):
        word = toks[i].word
        if any(c.isdigit() for c in word):
            following = toks[i + 1].word if i + 1 < len(toks) else ""
            values, end = _digits(word), i + 1
            scale = _SCALES.get(following) or (word.endswith("k") and word[:-1].isdigit() and 1000)
            if scale and len(values) == 1 and values[0].replace(".", "", 1).isdigit():
                values = [f"{float(values[0]) * scale:.0f}"]
                end += following in _SCALES
            facts += [Fact("number", v, i, end) for v in values]
            i = end
        elif english and (word in numbers._ORDINAL_WORDS or numbers._is_number_word(word) and word not in ("a", "and")):
            end = i + 1
            while end < len(toks) and (numbers._is_number_word(toks[end].word) or toks[end].word in numbers._ORDINAL_WORDS):
                end += 1
            while toks[end - 1].word in ("a", "and"):
                end -= 1
            spoken = " ".join(t.word + "," * t.pause for t in toks[i:end])
            before = toks[i - 1].word if i else ""
            for w in tokens(numbers.convert_numbers(spoken)):
                value = _spoken_value(w.word)
                if value is not None and facts and facts[-1].start == i and w.word in _SCALES:
                    facts[-1] = Fact("number", f"{float(facts[-1].value) * value:.0f}", i, end)
                elif value is not None:
                    vague = w.word in ("one", "first") or (
                        w.word == "second" and before not in ("the", "my", "our", "your", "his", "her", "their"))
                    facts.append(Fact("number", str(value), i, end, required=not vague))
                else:
                    facts += [Fact("number", v, i, end) for v in _digits(w.word)]
            i = end
        elif word in lang.number_words:
            value = lang.number_words[word]
            if value in range(30, 100, 10) and [t.word for t in toks[i + 1:i + 2]] == ["y"] \
                    and i + 2 < len(toks) and lang.number_words.get(toks[i + 2].word, 10) < 10:
                value += lang.number_words[toks[i + 2].word]    # treinta y cinco
                facts.append(Fact("number", str(value), i, i + 3))
                i += 3
                continue
            facts.append(Fact("number", str(value), i, i + 1))
            i += 1
        else:
            unit, und, tens = word.partition("und")             # fünfundzwanzig
            if und and tens in lang.number_words and (unit == "ein" or unit in lang.number_words):
                facts.append(Fact("number", str(lang.number_words[tens] + lang.number_words.get(unit, 1)), i, i + 1))
            i += 1
    return facts


def _is_name(toks: list[Token], i: int) -> bool:
    """A capital that no sentence start explains."""
    raw = toks[i].raw
    return (raw[0].isupper() and i > 0 and not toks[i - 1].stop
            and toks[i].word != "i" and not toks[i].word.startswith("i'"))


def _base(word: str) -> str:
    return word.removesuffix("'s")


def facts_in(toks: list[Token], lang: Language) -> list[Fact]:
    facts = _number_facts(toks, lang)
    for i, t in enumerate(toks):
        word = _base(t.word)
        if word in lang.days or word.removesuffix("s") in lang.days:
            facts.append(Fact("day", word if word in lang.days else word[:-1], i, i + 1))
        elif word in lang.months and (t.raw[0].isupper() or not lang.capital_is_name):
            facts.append(Fact("month", word, i, i + 1))
        elif lang.capital_is_name and not any(c.isdigit() for c in word) and _is_name(toks, i):
            facts.append(Fact("name", word, i, i + 1))
    return sorted(facts, key=lambda f: f.start)


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    strong: bool


def cues_in(toks: list[Token], lang: Language) -> list[Cue]:
    """Runs of correction cues: "actually, no, wait, make it" is one."""
    words = [t.word for t in toks]
    cues: list[Cue] = []
    i = 0
    while i < len(words):
        for phrase in lang.cues.get(words[i], ()):
            if tuple(words[i:i + len(phrase)]) != phrase:
                continue
            joined = bool(cues) and cues[-1].end == i
            # A bare "no" is an answer or a negation, unless it stands apart: "3, no, 4".
            apart = i and toks[i - 1].pause and (
                toks[i].pause or bool(_number_facts(toks[i + 1:i + 2], lang)))
            if phrase in (("no",), ("nein",)) and not (joined or apart):
                continue
            end, strong = i + len(phrase), phrase in lang.strong_cues
            if joined:
                cues[-1] = Cue(cues[-1].start, end, cues[-1].strong or strong)
            else:
                cues.append(Cue(i, end, strong))
            i = end
            break
        else:
            i += 1
    return cues


# ── the rules ────────────────────────────────────────────────────────────

_NEAR = 3      # words between a mistake and its cue
_RESTATED = 5  # words between the cue and the replacement


def _sounds_like(a: str, b: str) -> bool:
    return 2 * min(len(a), len(b)) >= max(len(a), len(b)) \
        and difflib.SequenceMatcher(None, a, b).ratio() >= 0.6


def _name_kept(name: str, words: list[str], lang: Language) -> bool:
    """Also when respelled, which is what a correction of a misheard name is."""
    pairs = {a + b for a, b in zip(words, words[1:]) if _is_content(a, lang) and _is_content(b, lang)}
    return any(_sounds_like(name, w) for w in {_base(w) for w in words} | pairs)


def _taken_back(said: list[Token], lost: list[Fact], kept: list[Fact], cues: list[Cue], lang: Language) -> set[Fact]:
    """The lost facts the speaker replaced. Each replacement serves once, so
    "Tom and Anna, sorry, Maria" gives up Anna, not Tom."""
    gone: set[Fact] = set()
    used: set[Fact] = set()
    for fact in sorted(lost, key=lambda f: -f.start):
        cue = next((c for c in cues if 0 <= c.start - fact.end <= _NEAR), None)
        if cue is None:
            continue
        before = {t.word for t in said[max(0, fact.start - 8):cue.start]}
        for new in (*kept, *gone):
            if new.kind != fact.kind or new in used or not 0 <= new.start - cue.end <= _RESTATED:
                continue
            between = [t.word for t in said[cue.end:new.start]]
            if all(w in before or w in lang.common or w in lang.fillers
                   or any(c.start <= cue.end + k < c.end for c in cues)
                   or any(f.start <= cue.end + k < f.end for f in (*kept, *lost)) for k, w in enumerate(between)):
                gone.add(fact)
                used.add(new)
                break
    return gone


def _is_negation(word: str, lang: Language) -> bool:
    return word in lang.negations or word.endswith("n't")


def _negations(toks: list[Token], lang: Language) -> list[int]:
    return [i for i, t in enumerate(toks) if _is_negation(t.word, lang)]


_SHRUG = ("i", "don't", "know")


def _is_shrug(words: list[str], i: int) -> bool:
    """"I don't know" thrown in, not "I don't know whether …"."""
    return tuple(words[i:i + 3]) == _SHRUG and (
        i + 3 >= len(words) or words[i + 3] in ("i", "we", "you", "they", "and", "but", "so"))


def _negation_may_go(words: list[str], i: int, cues: list[Cue]) -> bool:
    word = words[i]
    if any(c.start <= i < c.end for c in cues) or (i and _is_shrug(words, i - 1)):
        return True
    if word in words[i + 1:i + 6]:                              # said twice
        return True
    cue = next((c for c in cues if 0 <= c.start - i - 1 <= _RESTATED), None)
    if cue is None or cue.end >= len(words):
        return False
    # "I can't come, no wait, I can come": the same thing, now without it.
    positive = {"can't": "can", "won't": "will"}.get(word, word.removesuffix("n't"))
    restated = set(words[cue.end:cue.end + 6])
    return positive in words[cue.end:cue.end + 4] or bool(set(words[i + 1:cue.start]) & restated) \
        or len(set(words[max(0, i - 5):i]) & restated) >= 2


def _is_content(word: str, lang: Language) -> bool:
    return len(word) > 2 and word not in lang.common and word not in lang.fillers \
        and not _is_negation(word, lang)


def _content_after(words: list[str], i: int, n: int, lang: Language) -> set[str]:
    """The next `n` content words in the clause (their first letters: "ship"
    is "shipping")."""
    found: list[str] = []
    for w in words[i + 1:]:
        if len(found) == n or w in ("but", "and", "because", "so"):
            break
        if _is_content(w, lang):
            found.append(w[:4])
    return set(found)


def _content_before(words: list[str], i: int, n: int, lang: Language) -> set[str]:
    return set([w[:4] for w in words[:i] if _is_content(w, lang)][-n:])


def _changed_facts(said: list[Token], wrote: list[Token], items: int, lang: Language) -> str:
    """Why the facts of `wrote` are not those of `said`, or ""."""
    cues = cues_in(said, lang)
    old, new = facts_in(said, lang), facts_in(wrote, lang)
    words, written = [t.word for t in said], [t.word for t in wrote]
    said_values = {(f.kind, f.value) for f in old}
    for f in new:
        if f.kind != "name" and f.required and (f.kind, f.value) not in said_values:
            return "numbers" if f.kind == "number" else "names"
        if f.kind == "name" and not _name_kept(f.value, words, lang):
            return "names"

    values = {(f.kind, f.value) for f in new}

    def kept(f: Fact) -> bool:
        if f.kind != "name":
            return (f.kind, f.value) in values
        halves = [o for o in old if o.kind == "name"]           # "Cooper Netties": Kubernetes
        return any(_name_kept(name, written, lang) for name in (
            f.value, *(o.value + f.value for o in halves if o.end == f.start),
            *(f.value + o.value for o in halves if o.start == f.end)))

    lost = [f for f in old if f.required and not kept(f)]
    gone = _taken_back(said, lost, [f for f in old if kept(f)], cues, lang)
    for f in lost:
        # "two things: first …, the second …" written as a list of two
        listed = f.kind == "number" and items and float(f.value.replace(",", ".").replace(":", ".")) <= items and (
            words[f.start] in numbers._ORDINAL_WORDS or words[f.end:f.end + 1] and words[f.end] in _COUNTED)
        if f not in gone and not listed:
            return "numbers" if f.kind == "number" else "names"

    order = [f.value for f in old if f.kind == "number"]
    for f in new:       # "15 people in room 4" is not "4 people in room 15"
        if f.kind == "number" and f.required:
            if f.value not in order and f.value in {o.value for o in new[:new.index(f)]}:
                continue
            if f.value not in order:
                return "numbers"
            order = order[order.index(f.value) + 1:]

    was, now = _negations(said, lang), _negations(wrote, lang)
    if not sum(not _negation_may_go(words, i, cues) for i in was) <= len(now) <= len(was):
        return "negation"
    for i in now:       # still said of the same thing
        about = _content_after(written, i, 2, lang) or _content_before(written, i, 2, lang)
        if about and not any(about & (_content_after(words, k, 4, lang) | _content_before(words, k, 2, lang))
                             for k in was):
            return "negation"
    return ""


def _filler_at(words: list[str], i: int, lang: Language) -> int:
    """How many words of filler start at `i`."""
    if _is_shrug(words, i):
        return 3
    return next((len(p) for p in lang.filler_phrases if tuple(words[i:i + len(p)]) == p),
                int(words[i] in lang.fillers))


def _without_filler(words: list[str], start: int, end: int, lang: Language) -> list[int]:
    kept, i = [], start
    while i < min(end, len(words)):
        step = _filler_at(words, i, lang)
        if not step:
            kept.append(i)
        i += step or 1
    return kept


def _may_delete(said: list[Token], i1: int, i2: int, lang: Language) -> bool:
    """A deleted run is filler, repetitions, a false start or a mistake the
    speaker took back. Whatever numbers, names or negations are in it have
    been checked already."""
    words = [t.word for t in said]
    run, after = words[i1:i2], words[i2:i2 + 8]
    # Filler aside, what is in the run and not said again right after it, nor
    # right before?
    places = _without_filler(words, i1, i2 + 8, lang)
    core, inside = [words[i] for i in places], sum(i < i2 for i in places)
    before = [words[i] for i in _without_filler(words, max(0, i1 - 8), i1, lang)]
    left, k = [], 0
    while k < inside:
        n = next((n for n in range(inside - k, 0, -1) if core[k:k + n] in (
            core[k + n:k + 2 * n], (before + core[:k])[-n:])), 0)
        if not n:
            left.append(places[k])
        k += n or 1
    if not left:
        return True
    if not after:
        return False
    lost = [i for i in left if _is_content(words[i], lang) and words[i] not in after]
    again = run[0] == after[0] or (             # "we should we must", "if we, when we"
        said[i2 - 1].pause and len(run) <= 6 and bool(set(run) & set(after[:3])))
    if again and len(lost) <= 1:
        return True
    cue = next((c for c in cues_in(said, lang) if i1 < c.start < i2), None)
    return cue is not None and len(run) <= 14 and (cue.strong or sum(i < cue.start for i in lost) <= 1)


def _loses_content(said: list[Token], wrote: list[Token], lang: Language) -> bool:
    """Three content words in a row left no trace, and no cue took them back."""
    traces = {t.word[:4] for t in wrote}
    cues = cues_in(said, lang)
    checked = {i for f in (*_number_facts(said, lang), *cues) for i in range(f.start, f.end)}
    run = 0
    for i, t in enumerate(said):
        if not _is_content(t.word, lang) or i in checked:
            continue
        taken_back = any(0 < c.start - i <= 8 for c in cues)
        run = run + 1 if t.word[:4] not in traces and not taken_back else 0
        if run == 3:
            return True
    return False


# ── the modes ────────────────────────────────────────────────────────────

_MARKDOWN = ("**", "__", "`", "# ", "* ", "- ")


def check(said: str, wrote: str, mode: str, language: str = "auto") -> str:
    """"" when `wrote` may replace `said`, else a one-word reason.

    fix     misheard words only: a handful of words change
    grammar like fix, but endings, small words and punctuation may change too
    clean   words are only deleted: filler, repetitions, false starts, slips
    ramble  a free edit: reordered, condensed, turned into a list ("polish" too)
    custom  the user's own prompt, which may ask for a translation or a
            summary: only refusals and runaway answers are caught
    """
    if mode == "polish":
        mode = "ramble"
    if looks_like_refusal(wrote, said):
        return "refusal"
    factor, room = {"custom": (3.0, 300), "ramble": (2.5, 200)}.get(mode, (2.0, 40))
    if len(wrote) > max(int(len(said) * factor), len(said) + room):
        return "expanded"
    if mode == "custom":
        return ""
    if len(wrote) < len(said) * 0.3 and mode == "grammar" or len(said) >= 80 and len(wrote) < len(said) * 0.1:
        return "collapsed"
    if mode in ("fix", "clean") and any(m in wrote and m not in said for m in _MARKDOWN):
        return "markdown"

    lang = language_of(said, language)
    items = len(_LIST_ITEM.findall(wrote))
    a, b = tokens(said), tokens(_LIST_ITEM.sub("", wrote))
    reason = _changed_facts(a, b, items, lang)
    if reason:
        return reason
    if mode == "ramble":
        if "?" in said and "?" not in wrote and not re.search(r"\b(right|you know)\?\s*$", said):
            return "answered"
        return "deleted_content" if _loses_content(a, b, lang) else ""
    if mode == "grammar":
        return ""

    # What numbers.py wrote as a digit does not become a word again.
    digits = {d for t in b for d in _digits(t.word)}
    kept = {f.value for f in _number_facts(b, lang)}
    if any(d in kept - digits for t in a for d in _digits(t.word)):
        return "numbers"
    if mode == "fix":
        before, after = said.split(), wrote.split()
        if before and abs(len(after) - len(before)) / len(before) > 0.2:
            return "wordcount"
        return "editratio" if difflib.SequenceMatcher(a=before, b=after).ratio() < 0.7 else ""

    replaced = deleted = 0
    cues = cues_in(a, lang)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=[t.word for t in a], b=[t.word for t in b], autojunk=False).get_opcodes():
        if tag == "insert":
            return "inserted"
        if tag == "replace":
            replaced += max(i2 - i1, j2 - j1)
        if tag == "delete":
            if not _may_delete(a, i1, i2, lang):
                return "deleted_content"
            if not any(i1 <= c.start < i2 for c in cues):
                deleted += i2 - i1
    if replaced > max(3, int(0.15 * len(a))):
        return "reworded"
    return "overdeleted" if deleted > 0.5 * len(a) else ""   # "I really like you" is all filler
