"""May this rewrite replace what was said?

One answer for every model that edits a dictation (`postcorrect`, `llm`), in
every mode. A number, a name, a weekday or a negation may go only when the
speaker took it back: a correction cue follows ("no wait", "sorry", "make it")
and then a replacement of the same kind, which survives. A new one is never
accepted. On top of that each mode limits how much may change at all: only
`ramble` may choose other words, in the others a word gives way to one that
sounds like it.

A refused rewrite costs little (the text stays as recognised); a wrong one
accepted changes what the user said. So: when in doubt, refuse.
"""
from __future__ import annotations

import difflib
import functools
import logging
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from voiceio import numbers
from voiceio.llm_prompts import looks_like_refusal

log = logging.getLogger(__name__)


def _words(text: str) -> frozenset[str]:
    return frozenset(text.split())


def _phrases(text: str) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(p.split()) for p in text.split(", "))


def _numbered(text: str) -> dict[str, int]:
    """Number words from two on."""
    return {w: n for n, w in enumerate(text.split(), 2)}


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
    not_prefix: str = ""                       # "nechci" is "chci" with a not in it
    not_inside: str = ""                       # a pattern: every "not" within a word, or in unspaced text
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
        filler_phrases=_phrases("all right, by the way, and so on, the thing is"),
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
    # Without cues: nothing counts as taken back.
    "fr": Language(
        common=_words("le la les un une des de du et est que qui dans pour je il elle nous vous ce au avec sur sont "
                      "ne se en y a on tu me te son sa ses mon ma mes par plus mais ou où très aux cette"),
        negations=_words("pas jamais rien aucun aucune sans ni non"),
        days=_words("lundi mardi mercredi jeudi vendredi samedi dimanche aujourd'hui demain hier"),
        months=_words("janvier février mars avril mai juin juillet août septembre octobre novembre décembre"),
        number_words=_numbered("deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize"),
    ),
    "it": Language(
        common=_words("il lo la gli le un una di del della e è che per con sono in si da ho ma questo mi ti ci "
                      "al alla nel nella più o ha hai se su"),
        negations=_words("non mai niente nulla nessuno nessuna nessun senza né no"),
        days=_words("lunedì martedì mercoledì giovedì venerdì sabato domenica oggi domani ieri"),
        months=_words("gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre"),
        number_words=_numbered("due tre quattro cinque sei sette otto nove dieci undici dodici"),
    ),
    "pt": Language(
        common=_words("o a os as um uma de do da e é que para com em se no na por mais eu você me ao à dos das "
                      "ele ela está são mas ou como já"),
        negations=_words("não nunca jamais nada ninguém sem nem nenhum nenhuma"),
        days=_words("segunda-feira terça-feira quarta-feira quinta-feira sexta-feira segunda terça quarta quinta "
                    "sexta sábado domingo hoje amanhã ontem"),
        months=_words("janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro"),
        number_words=_numbered("dois três quatro cinco seis sete oito nove dez onze doze")
        | {"duas": 2},
    ),
    "nl": Language(
        common=_words("de het een en van is dat in op te voor met zijn wij ik je hij maar aan er we ze ook als om "
                      "bij of naar dit die wat heb heeft"),
        negations=_words("niet geen nooit niets niks niemand zonder noch nee"),
        days=_words("maandag dinsdag woensdag donderdag vrijdag zaterdag zondag vandaag morgen gisteren"),
        months=_words("januari februari maart april mei juni juli augustus september oktober november december"),
        number_words=_numbered("twee drie vier vijf zes zeven acht negen tien elf twaalf"),
    ),
    "pl": Language(negations=_words("nie nigdy nikt nic bez żaden żadna żadne ani")),
    "sv": Language(negations=_words("inte aldrig ingen inget inga utan nej ej")),
    "da": Language(negations=_words("ikke aldrig ingen intet uden nej")),
    "no": Language(negations=_words("ikke aldri ingen ingenting uten nei")),
    "cs": Language(negations=_words("ne není nikdy nikdo nic bez žádný žádná žádné ani"), not_prefix="ne"),
    "sk": Language(negations=_words("nie niet nikdy nikto nič bez žiadny žiadna žiadne ani"), not_prefix="ne"),
    "sl": Language(negations=_words("ne ni nisem nisi nismo niste niso nimam nima nočem noče nikoli nihče nič brez "
                                    "noben nobena nobeno")),
    "hr": Language(negations=_words("ne nije nisam nisi nismo niste nisu nemam nema neću neće nikad nikada nitko "
                                    "ništa bez ni niti nemoj nemojte")),
    "bg": Language(negations=_words("не няма нямам никога никой нищо без нито")),
    "el": Language(negations=_words("δεν δε μη μην όχι ποτέ κανείς κανένας καμία τίποτα χωρίς ούτε")),
    "ro": Language(negations=_words("nu n-am n-ai n-a n-are n-au niciodată nimeni nimic fără nici")),
    "hu": Language(negations=_words("nem ne nincs nincsenek sem se soha senki semmi nélkül")),
    "fi": Language(negations=_words("ei en et emme ette eivät eikä älä älkää ilman")),
    "et": Language(negations=_words("ei ära ärge pole polnud mitte kunagi ilma")),
    "lt": Language(negations=_words("ne nėra niekada niekas nieko be nei"), not_prefix="ne"),
    "lv": Language(negations=_words("ne nē nav nekad neviens neviena nekas neko bez"), not_prefix="ne"),
    "mt": Language(negations=_words("mhux ma mhix mingħajr qatt")),
    "ru": Language(negations=_words("не нет никогда никто ничего без ни")),
    "uk": Language(negations=_words("не ні немає ніколи ніхто нічого без")),
    # "istemiyorum" is "istiyorum" with a not in it, "gelme" is "gel".
    "tr": Language(negations=_words("değil hayır yok asla hiç"),
                   not_inside=r"m[ıiuü]yor|m[ae](?:d[ıi]|z|y[ıiae]|m[ıi]ş|mal|mel|s[ıi]n)|\w\wm[ae]\b"),
    "zh": Language(not_inside="[不没沒别別未无無非勿莫]"),
    "yue": Language(not_inside="[唔冇咪不没沒别別未无無非勿莫]"),
    "ja": Language(not_inside="ない|なかっ|なく|なけれ|なきゃ|ません|ずに|せず|[無不非未]"),
    "ko": Language(not_inside=r"않|못|없|아니[에야었]|아닙|아닌|지 ?마|말아|\b안(?=\s)"),
    "th": Language(not_inside="ไม่|อย่า|มิได้"),
    "ar": Language(not_inside=r"\b[وف]?(?:لا|لم|لن|ليس\w*|لست\w*|ما|مش|مو|غير|بدون)\b"),
    "fa": Language(not_inside=r"\bن(?:می|ه\b|یست|خواه|باید|دار|کن|شد)|\bبدون\b"),
    "he": Language(not_inside=r"\b[ושה]?(?:לא|אין|אל|בלי|אף)\b"),
    "hi": Language(negations=_words("नहीं नही मत ना न बिना")),
    "vi": Language(negations=_words("không chưa chẳng chả đừng")),
    "id": Language(negations=_words("tidak bukan jangan belum tanpa nggak enggak")),
    "ms": Language(negations=_words("tidak bukan jangan belum tanpa")),
    "ca": Language(negations=_words("no mai res sense tampoc ningú")),
    "gl": Language(negations=_words("non nunca ninguén nin")),
    "af": Language(negations=_words("nie geen nooit niks niemand sonder")),
    "is": Language(negations=_words("ekki aldrei enginn engin ekkert án nei")),
    "mk": Language(negations=_words("не нема немам никогаш никој ништо без")),
    "be": Language(negations=_words("не ня няма ніколі ніхто нічога без")),
}
# As good as the same in this.
LANGUAGES["bs"] = LANGUAGES["hr"]
LANGUAGES["sr"] = Language(negations=LANGUAGES["hr"].negations | _words(
    "не није нисам ниси нисмо нисте нису немам нема нећу неће никад никада нико ништа без ни нити немој немојте"))


def language_of(text: str, language: str) -> Language:
    """The tables for `language`; for "auto", the one its small words fit best."""
    if language != "auto":
        return LANGUAGES.get(language, Language())
    said = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())
    return max(LANGUAGES.values(), key=lambda known: sum(
        w in known.common or w in known.negations or w in known.days or w in known.fillers for w in said))


# ── reading a text ───────────────────────────────────────────────────────

_EDGES = ".,;:!?\"'()[]{}*_`„“”«»¿¡…-"
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+", re.MULTILINE)
_DIGITS = re.compile(r"\d+(?:[.,:]\d+)*")
_SCALES = {"k": 1000, "thousand": 1000, "million": 1_000_000, "billion": 1_000_000_000}
_COUNTED = _words("things points items options reasons topics steps questions tasks")
# "one" before these is hardly a count: "one thing", "one more", "one day".
_LOOSE_ONE = _words("thing point item option reason topic step question task more last other another day time "
                    "moment second minute way hand guy person")
# The same thing, written short.
_SHORT = {short: full for full, forms in {
    "doctor": "dr", "mister": "mr", "missus": "mrs", "professor": "prof", "versus": "vs",
    "percent": "%", "kilometer": "km kilometers kilometre kilometres", "kilogram": "kg kilograms kilo kilos",
    "centimeter": "cm centimeters centimetre centimetres", "millimeter": "mm millimeters millimetre millimetres",
    "hour": "hr hrs hours", "minute": "mins minutes", "second": "secs seconds", "millisecond": "ms milliseconds",
    "kilobyte": "kb kilobytes", "megabyte": "mb megabytes", "gigabyte": "gb gigabytes", "terabyte": "tb terabytes",
    "am": "a.m", "pm": "p.m", "okay": "ok", "dollar": "dollars", "euro": "euros",
}.items() for short in forms.split()}
_TITLES = _words("dr mr mrs ms prof vs")
_CURRENCY = {"$": "dollar", "€": "euro", "£": "pound", "¥": "yen"}
# Written signs as words, so that "5%" and "5 percent" read the same.
_SPELLED = [(re.compile(pattern, re.IGNORECASE), word) for pattern, word in (
    ("−", "-"),
    (r"\b(?:per cent|por ciento|por cento|pour cent|per cento|prozent|procent)\b", "percent"),
    (r"(?<=\d)\s*%", " percent"),
    (r"(?<=\d)[ \t]+-[ \t]+(?=\d)", " minus "),
    (r"(?<=\d)(?=(?:km|kg|cm|mm|kb|mb|gb|tb|ms|hrs?|mins|secs|am|pm|a\.m|p\.m)\b)", " "),
    (r"([$€£¥])\s*(\d+(?:[.,:]\d+)*(?:\s*(?:k|thousand|million|billion)\b)?)",
     lambda m: f"{m[2]} {_CURRENCY[m[1]]}"),
)]
# Common enough that swapping one for another is a different person, however
# alike they sound (John, Joan). None that is also a word (Will, Mark, Rose).
FIRST_NAMES = _words("""
    aaron abigail adam adrian agnes ahmed aisha alan albert alejandro alex alexander alexandra alfred ali alice alicia
    alina amanda amelia amy ana andrea andreas andrew angela anita anja ann anna anne annie anthony antonio anton
    arthur ashley barbara beatrice ben benjamin bernard betty beth bob bobby brandon brenda brian bruce bruno camila
    carl carla carlos carmen carol caroline carolina catherine cathy charles charlotte chloe chris christian
    christina christine christopher claire clara claudia claus colin connor craig cynthia dan daniel daniela
    danielle david deborah denise dennis derek diana diane diego dominic donald donna dorothy doug douglas dylan
    eduardo edward elena eleanor eli elias elizabeth ella ellen emily emma eric erik erika ernest esther ethan eva
    evelyn fatima felix fernando fiona florian francesca francesco francis francisco frederick fritz gabriel
    gabriela gary george gerald gina giovanni giulia gloria gordon greg gregory hannah hans harold harry hassan heather
    heidi helen helena helga henry howard hugo ian ibrahim ines ingrid irene isaac isabel isabella ivan jacob
    jake james jan jane janet janice jason javier jean jeff jeffrey jennifer jenny jeremy jesse jessica jim jimmy
    joan joanna joe joel johan johanna john johnny jon jonas jonathan jordan jorge jose joseph josh joshua juan
    judith judy julia julian julie juan justin karen karl karin kate katherine kathleen kathy katie keith kelly ken kenneth
    kevin kim klaus kurt kyle larry laura lauren leah lena leo leon leonard lewis liam linda lisa logan louis louise
    luca lucas lucia lucy luis luisa lukas luke lydia madison magdalena manuel marco marcus margaret maria mariam
    marie marina mario marion marta martha martin martina mary mateo matthew matthias max maya megan mehmet melissa
    mia michael michelle miguel mike miriam mohamed mohammed monica monika nancy naomi natalie natasha nathan neil
    nicholas nick nicole nina noah nora norman oliver olivia omar oscar otto pablo pamela patricia patrick paul paula
    paulo pedro peter petra philip pierre priya rachel ralph ravi raymond rebecca renate ricardo richard rita robert
    roberto robin roger roland ronald ruth ryan sabine sally sam samantha samuel sandra sara sarah scott sean sebastian
    sergio sharon simon simone sofia sonia sophia sophie stefan stefanie stella stephanie stephen steve steven stuart
    susan susanne suzanne sven sylvia tamara tanja tara ted teresa terry theo theresa thomas tiffany tim timothy tina
    tobias todd tom tommy tony tyler uwe valentina valeria vanessa veronica victor victoria vincent virginia
    walter wanda wendy werner william wolfgang xavier yasmin yusuf yvonne zoe zachary
""")


def _spelled_out(text: str) -> str:
    for pattern, word in _SPELLED:
        text = pattern.sub(word, text)
    return text


@dataclass(frozen=True)
class Token:
    word: str       # lowercase, no punctuation around it
    raw: str
    pause: bool     # punctuation follows
    stop: bool      # a sentence ends here
    minus: bool = False     # "-5"


def tokens(text: str) -> list[Token]:
    out = []
    for line in re.sub(r"[ \t]*[—–][ \t]*", ", ", text.replace("’", "'")).splitlines():
        found = [(raw, raw.strip(_EDGES)) for raw in line.split() if raw.strip(_EDGES)]
        for i, (raw, word) in enumerate(found):
            last = i == len(found) - 1
            ends = raw[-1] if word.lower() not in _TITLES else ""       # "Dr. Smith" is one sentence
            out.append(Token(_SHORT.get(word.lower(), word.lower()), word, last or ends in tuple(".,;:!?…"),
                             last or ends in tuple(".!?…"), bool(re.match(r"[\"'(\[]*-\d", raw))))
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


def _scaled(value: str, by: float) -> str:
    """"2.5" by a million; what is no plain number ("1.2.3") stays."""
    number = _as_number(value)
    return value if number is None else f"{number * by:.0f}"


def _as_number(value: str) -> float | None:
    try:
        return float(value.replace(",", ".").replace(":", "."))
    except ValueError:
        return None


def _spoken_value(word: str) -> int | None:
    if word in numbers._ORDINAL_WORDS:
        return numbers._ORDINAL_WORDS[word][0]
    return numbers._ONES.get(word, numbers._SCALES.get(word))


def _number_facts(toks: list[Token], lang: Language) -> list[Fact]:
    """The numbers, each with its sign and its percent."""
    found = _plain_numbers(toks, lang)
    ends = {f.end for f in found}
    facts: list[Fact] = []
    for f in reversed(found):       # backwards: "5 to 10 percent" are two of them
        start, end, value = f.start, f.end, f.value
        said_minus = start > 0 and toks[start - 1].word == "minus" and start - 1 not in ends
        if toks[start].minus or said_minus:
            start -= said_minus
            if not any(o.start == f.start for o in found[:found.index(f)]):
                value = "-" + value
        after = facts[-1] if facts else None
        joined = after is not None and after.value.endswith("%") and (
            after.start == end + 1 and toks[end].word in _RANGE or after.start == start and after.end > end)
        if joined or end < len(toks) and toks[end].word == "percent":
            value += "%"
            end += not joined
        facts.append(Fact("number", value, start, end, f.required))
    return facts[::-1]


_RANGE = _words("to or and bis und oder a y o à et ou e tot en of")


def _plain_numbers(toks: list[Token], lang: Language) -> list[Fact]:
    english = lang is LANGUAGES["en"]
    facts: list[Fact] = []
    i = 0
    while i < len(toks):
        word = toks[i].word
        if any(c.isdigit() for c in word):
            following = toks[i + 1].word if i + 1 < len(toks) else ""
            values, end = _digits(word), i + 1
            scale = _SCALES.get(following) or (re.fullmatch(r"\d+(\.\d+)?k", word) and 1000)
            if scale and len(values) == 1 and _as_number(values[0]) is not None:
                values = [_scaled(values[0], scale)]
                end += following in _SCALES
            facts += [Fact("number", v, i, end) for v in values]
            i = end
        elif english and (word in numbers._ORDINAL_WORDS or numbers._is_number_word(word) and word not in ("a", "and")):
            end = i + 1
            while end < len(toks) and (numbers._is_number_word(toks[end].word) or toks[end].word in numbers._ORDINAL_WORDS):
                end += 1
            while toks[end - 1].word in ("a", "and"):
                end -= 1
            decimal = numbers._match_decimal([t.word + "," * t.pause for t in toks], i)
            if decimal is not None and decimal[0][0].isdigit():     # "two point five thousand"
                end = i + decimal[1] - decimal[0].rstrip(",").endswith("%")
            spoken = " ".join(t.word + "," * t.pause for t in toks[i:end])
            before = toks[i - 1].word if i else ""
            for w in tokens(numbers.convert_numbers(spoken)):
                value = _spoken_value(w.word)
                if value is not None and facts and facts[-1].start == i and w.word in _SCALES:
                    facts[-1] = Fact("number", _scaled(facts[-1].value, value), i, end)
                elif value is not None:
                    vague = w.word == "first" or w.word == "one" and not _counts_one(toks, i, end, lang) or (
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


def _counts_one(toks: list[Token], i: int, end: int, lang: Language) -> bool:
    """"one tablet", not "this one is", "no one", "one more thing"."""
    if end != i + 1 or end >= len(toks) or toks[i].pause:
        return False
    before, after = toks[i - 1].word if i else "", toks[end].word
    return before not in ("no", "the", "this", "that", "which", "every", "each", "any", "another") \
        and after not in _LOOSE_ONE and _is_content(after, lang)


def _is_name(toks: list[Token], i: int, lang: Language) -> bool:
    """A capital that no sentence start explains, or a well-known first name."""
    raw = toks[i].raw
    if not raw[0].isupper() or toks[i].word == "i" or toks[i].word.startswith("i'"):
        return False
    return _base(toks[i].word) in FIRST_NAMES or lang.capital_is_name and i > 0 and not toks[i - 1].stop


def _base(word: str) -> str:
    return word.removesuffix("'s")


def facts_in(toks: list[Token], lang: Language) -> list[Fact]:
    facts = _number_facts(toks, lang)
    for i, t in enumerate(toks):
        word = _base(t.word)
        if word in lang.days or word.removesuffix("s") in lang.days:
            facts.append(Fact("day", word if word in lang.days else word[:-1], i, i + 1))
        elif word in lang.months and (t.raw[0].isupper() or lang is not LANGUAGES["en"]):   # "may", "march"
            facts.append(Fact("month", word, i, i + 1))
        elif not any(c.isdigit() for c in word) and _is_name(toks, i, lang):
            facts.append(Fact("name", word, i, i + 1))
    return sorted(facts, key=lambda f: f.start)


@dataclass(frozen=True)
class Cue:
    start: int
    end: int
    strong: bool


def _is_conditional(toks: list[Token], i: int) -> bool:
    start = next((k + 1 for k in range(i - 1, -1, -1) if toks[k].stop), 0)
    return any(t.word in ("if", "when", "whenever", "once", "unless") for t in toks[start:i])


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
            # "If the limit is 10, make it 20" tells what to do then.
            if phrase in (("make", "it"), ("make", "that")) and not joined and _is_conditional(toks, i):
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


# Soundex, near enough: letters that sound alike share a digit.
_CODES = {c: d for d, letters in enumerate(("bfpv", "cgjkqsxzß", "dt", "l", "mnñ", "r"), 1) for c in letters}
_TURNS = _words("un dis en de in im il ir ex out up down re non over under min max pre post anti")


_WRITTEN = re.compile(r"[@/\\_]|\w\.\w")


def _sound(word: str) -> str:
    codes = [str(_CODES.get(c, "")) for c in word.replace("ph", "f").replace("gh", "").replace("wr", "r")]
    return "".join(c for c, before in zip(codes, ["", *codes]) if c and c != before)


def _turned(a: str, b: str) -> bool:
    """Alike by letters, opposite by meaning: increase and decrease, lock and
    unlock, careful and careless."""
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    for k in range(n, 2, -1):
        heads = a[:len(a) - k], b[:len(b) - k]
        if heads != ("", "") and all(h == "" or h in _TURNS for h in heads):
            return True
    return a.endswith("less") != b.endswith("less")


def _alike(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def _sounds_like(a: str, b: str, known: frozenset[str] = frozenset()) -> bool:
    """Could `a` have been misheard for `b`? With `b` in the user's own
    vocabulary (`known`) less will do."""
    if a == b:
        return True
    if _WRITTEN.search(a) or _WRITTEN.search(b):    # an address, a file: the same letters, or another one
        return re.sub(r"[\W_]", "", a) == re.sub(r"[\W_]", "", b) or b in known and _alike(a, b) >= 0.5
    if _turned(a, b) or 2 * min(len(a), len(b)) < max(len(a), len(b)):
        return False
    ratio = _alike(a, b)
    if _sound(a) == _sound(b) and ratio >= 0.4 or b in known and ratio >= 0.5:
        return True
    if min(len(a), len(b)) >= 5:
        return ratio >= 0.6
    return max(len(a), len(b)) > 3 and a[0] == b[0] and ratio >= 0.65


def _same_name(said: Token | str, wrote: str, known: frozenset[str]) -> bool:
    """A name respelled, never another person: "Cooper Netties" is Kubernetes,
    John is not Joan."""
    heard, wrote = _base(said if isinstance(said, str) else said.word), _base(wrote)
    if heard == wrote:
        return True
    if wrote in known:
        return _sounds_like(heard, wrote, known)
    if wrote in FIRST_NAMES or heard in FIRST_NAMES and (isinstance(said, str) or said.raw[0].isupper()):
        return False
    return not _turned(heard, wrote) and (
        len(_sound(heard)) > 1 and _sound(heard) == _sound(wrote) and _alike(heard, wrote) >= 0.4
        or min(len(heard), len(wrote)) >= 4 and _alike(heard, wrote) >= 0.75)


def _places(name: str, toks: list[Token], lang: Language, known: frozenset[str]) -> list[int]:
    """Where in what was said the written `name` comes from."""
    return [i for i, t in enumerate(toks) if _same_name(t, name, known) or (
        i + 1 < len(toks) and _is_content(t.word, lang) and _is_content(toks[i + 1].word, lang)
        and _same_name(t.word + _base(toks[i + 1].word), name, known))]


def _said_twice(toks: list[Token], start: int, end: int, lang: Language) -> bool:
    """toks[start:end] stand in words said twice in a row: "15 percent, 15
    percent", not "2 red and 2 blue"."""
    at = [i for i, t in enumerate(toks) if start <= i < end or t.word not in _HUMS or t.word not in lang.fillers]
    words = [toks[i].word for i in at]
    first, last = at.index(start), at.index(end - 1)
    for n in range(max(1, last - first + 1), 9):
        for s in range(max(0, last - n + 1), first + 1):
            run = words[s:s + n]
            if len(run) < n or run not in (words[s + n:s + 2 * n], words[s - n:s] if s >= n else None):
                continue
            if n > last - first + 1 or _is_negation(words[first], lang):
                return True
            # The bare number twice: "two, two tickets", not "5 5 5 1"
            around = words[max(0, first - 2):first] + words[last + 1:last + 3]
            if (toks[end - 1].pause or first and toks[at[first - 1]].pause) and \
                    sum(bool(_plain_numbers(tokens(w), lang)) for w in around) == 1:
                return True
    return False


_HUMS = _words("um uh er erm ah eh hmm mm like you know i mean äh ähm öh hm este euh")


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


def _not_prefix_changed(said: list[str], wrote: list[str], prefix: str) -> bool:
    """"nechci" became "chci" or the other way round: in the same place,
    moved, or with another ending ("nepodepíšu", "podepíši")."""
    was, now = Counter(said), Counter(wrote)
    gone, new = was - now, now - was
    for a, b in ((gone, new), (new, gone)):
        for stem in (w[len(prefix):] for w in a if w.startswith(prefix)):
            if stem in b or len(stem) >= 4 and any(w.startswith(stem[:4]) for w in b):
                return True
    words = {*said, *wrote}
    pairs = {w: w[len(prefix):] for w in words if w.startswith(prefix) and w[len(prefix):] in words}
    same = difflib.SequenceMatcher(a=[pairs.get(w, w) for w in said], b=[pairs.get(w, w) for w in wrote],
                                   autojunk=False) if pairs else None
    return same is not None and any(
        said[m.a + k] != wrote[m.b + k] for m in same.get_matching_blocks() for k in range(m.size))


def _not_inside_changed(said: Iterable[str], wrote: Iterable[str], pattern: str) -> bool:
    return len(re.findall(pattern, " ".join(said))) != len(re.findall(pattern, " ".join(wrote)))


def _unknown_not_changed(said: str, was: list[str], now: list[str]) -> bool:
    """With the language left to "auto" and no table that fits the text: did
    any language's "not" come or go?"""
    from voiceio.wordfreq import mostly_words_of, reads_as_english
    if reads_as_english(said):
        return False
    if _not_prefix_changed(was, now, "ne"):
        return True
    turkish = re.search("[ğış]", said.lower())      # in other languages its endings are whole words
    if any(_not_inside_changed(was, now, lang.not_inside) for lang in LANGUAGES.values()
           if lang.not_inside and (turkish or lang is not LANGUAGES["tr"])):
        return True
    best = language_of(said, "auto")
    code = next(c for c, lang in LANGUAGES.items() if lang is best)
    if code != "en" and best.common and mostly_words_of(code, said):
        return False        # its own rules have judged it
    every = frozenset().union(*(lang.negations for lang in LANGUAGES.values()))
    return [w for w in was if w in every] != [w for w in now if w in every]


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
        and not _is_negation(word, lang) and word not in ("minus", "percent")      # part of a number


def _content_after(toks: list[Token], i: int, n: int, lang: Language) -> set[str]:
    """The next `n` content words in the clause (their first letters: "ship"
    is "shipping")."""
    found: list[str] = []
    for t in toks[i + 1:]:
        if len(found) == n or t.word in ("but", "and", "because", "so"):
            break
        if _is_content(t.word, lang):
            found.append(t.word[:4])
        if t.pause and found:
            break
    return set(found)


def _content_before(toks: list[Token], i: int, n: int, lang: Language) -> set[str]:
    return set([t.word[:4] for t in toks[:i] if _is_content(t.word, lang)][-n:])


# One of these for the other turns a sentence round. Each row: this | that.
_OPPOSITES = [[_words(side) for side in row.split("|")] for row in (
    "less fewer lower below under beneath | more higher above over",
    "before | after", "minus | plus", "on | off", "up | down", "if | unless",
    "always | sometimes rarely seldom", "accept approve | reject decline refuse deny",
    "buy | sell", "start begin | stop", "open | close", "enable | disable", "increase raise | decrease reduce",
    "win | lose", "he him his himself | she her hers herself",
    "menos | más mais", "antes | después depois", "weniger | mehr", "vor vorher | nach nachher", "unter | über",
    "moins | plus", "avant | après", "meno | più", "prima | dopo", "minder | meer", "voor | na", "sous | sur",
)]


@functools.lru_cache(maxsize=1024)
def _opposites(word: str) -> tuple[tuple[int, int], ...]:
    """The rows and sides that have the word, or a form of it ("approved")."""
    return tuple((row, side) for row, pair in enumerate(_OPPOSITES) for side, words in enumerate(pair)
                 if any(word == w or len(w) > 4 and word.startswith(w[:-1]) for w in words))


def _sides(toks: list[Token]) -> dict[int, list[int]]:
    """By row, 0 and 1 for this and that, in the order said."""
    found: dict[int, list[int]] = {}
    for i, t in enumerate(toks):
        for row, side in _opposites(t.word):
            if t.word in ("over", "under") and not _plain_numbers(toks[i + 1:i + 2], LANGUAGES["en"]):
                continue    # "over the weekend"
            if found.setdefault(row, [])[-1:] != [side]:
                found[row].append(side)
    return found


def _is_part(short: list[int], long: list[int]) -> bool:
    rest = iter(long)
    return all(any(x == y for y in rest) for x in short)


def _turns_round(said: list[Token], wrote: list[Token]) -> bool:
    was, now = _sides(said), _sides(wrote)
    if any(not _is_part(now.get(row, []), sides) for row, sides in was.items()):
        return True
    return any(t.word == "minus" for t in said) and not any(t.word == "minus" or t.minus for t in wrote)


def _money(toks: list[Token], facts: list[Fact]) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for f in facts:
        if toks[f.end:f.end + 1] and toks[f.end].word in _CURRENCY.values():
            found.setdefault(f.value, set()).add(toks[f.end].word)
    return found


def _in_order(places: list[list[tuple[int, int]]]) -> bool:
    """Can each fact written be one said later than the fact before it?"""
    at = (-1, 0)
    for found in places:
        at = next((i for i in found if i > at), None)
        if at is None:
            return False
    return True


def _changed_facts(said: list[Token], wrote: list[Token], items: int, lang: Language, known: frozenset[str]) -> str:
    """Why the facts of `wrote` are not those of `said`, or ""."""
    cues = cues_in(said, lang)
    old, new = facts_in(said, lang), facts_in(wrote, lang)
    words = [t.word for t in said]
    reason = {"number": "numbers"}
    # Each fact written was said: where?
    places: dict[Fact, list[tuple[int, int]]] = {}      # word, and which fact of that word
    for f in new:
        places[f] = ([(i, 0) for i in _places(f.value, said, lang, known)] if f.kind == "name"
                     else [(o.start, k) for k, o in enumerate(old) if (o.kind, o.value) == (f.kind, f.value)])
        if f.required and not places[f]:
            return reason.get(f.kind, "names")

    count = Counter((f.kind, f.value) for f in new)
    said_count = Counter((f.kind, f.value) for f in old)
    if any(n > said_count[key] for key, n in Counter(
            (f.kind, f.value) for f in new if f.kind == "number" and f.required).items()):
        return "numbers"

    def kept(f: Fact) -> bool:
        if f.kind != "name":
            return bool(count[f.kind, f.value])
        return any(i <= f.start <= i + 1 for g in new for i, _ in places[g] if g.kind == "name") \
            or any(_same_name(said[f.start], t.word, known) for t in wrote)

    # Each fact said was written: a number as often as said.
    short = [f for f in old if f.required and (
        not kept(f) or f.kind == "number" and count[f.kind, f.value] < said_count[f.kind, f.value])]
    short = [f for f in short if f.kind != "number" or not _said_twice(said, f.start, f.end, lang)]
    gone = _taken_back(said, short, [f for f in old if kept(f)], cues, lang)
    left = Counter((f.kind, f.value) for f in short if f not in gone)
    for f in short:
        key = f.kind, f.value
        # "two things: first …, the second …" written as a list of two
        size = _as_number(f.value) if f.kind == "number" else None
        listed = items and size is not None and 0 < size <= items and (
            words[f.start] in numbers._ORDINAL_WORDS or words[f.end:f.end + 1] and words[f.end] in _COUNTED)
        if f not in gone and not listed and left[key] > (count[key] if f.kind == "number" else 0):
            return reason.get(f.kind, "names")

    # "Pay Tom 50 and Anna 60" is not "Pay Anna 50 and Tom 60".
    seen: set[str] = set()
    ordered = []
    for f in new:
        if f.required and not (f.kind == "name" and f.value in seen):   # named again, not "she"
            ordered.append(f)
        seen.add(f.value)
    kinds = {k: [f for f in ordered if f.kind in k.split()] for k in ("number", "name", "day month", "name number")}
    people, amounts = kinds["name"], kinds["number"]
    if min(len(people), len(amounts)) == 0 or len(people) + len(amounts) < 3:
        del kinds["name number"]
    for kind, facts in kinds.items():
        if not _in_order([places[f] for f in facts]):
            return "numbers" if kind == "number" else "names"
    before, after = _money(said, old), _money(wrote, new)
    if any(value in before and not money & before[value] for value, money in after.items()):
        return "numbers"
    if _turns_round(said, wrote):
        return "reversed"

    if lang.not_prefix and _not_prefix_changed(words, [t.word for t in wrote], lang.not_prefix):
        return "negation"
    if lang.not_inside and _not_inside_changed(words, [t.word for t in wrote], lang.not_inside):
        return "negation"
    was, now = _negations(said, lang), _negations(wrote, lang)
    must_stay = sum(not (_negation_may_go(words, i, cues) or _said_twice(said, i, i + 1, lang)) for i in was)
    if not must_stay <= len(now) <= len(was):
        return "negation"
    for i in now:       # still said of the same thing
        about = _content_after(wrote, i, 2, lang) or _content_before(wrote, i, 2, lang)
        if about and not any(about & (_content_after(said, k, 4, lang) | _content_before(said, k, 2, lang))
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
        said[i2 - 1].pause and len(left) <= 6 and bool(set(run) & set(after[:3])))
    if again and len(lost) <= 1:
        return True
    # "what I want is, uh, I want the sidebar"
    if inside > 1 and any(t.pause for t in said[max(0, i1 - 1):i2]) and all(words[i] in before for i in lost):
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

# One verb, though its forms do not sound alike (`grammar` may exchange them).
_FORMS = [_words(row) for row in (
    "go goes going went gone", "buy buys buying bought", "think thinks thinking thought",
    "bring brings bringing brought", "catch catches catching caught", "teach teaches teaching taught",
    "see sees seeing saw seen", "eat eats eating ate eaten", "say says saying said", "much many lot",
    "good well better best", "bad badly worse worst", "less fewer", "person people",
)]


def _heard_as(a: list[Token], b: list[Token], mode: str, lang: Language, known: frozenset[str]) -> bool:
    """Has every content word of `a` one in `b` that it sounds like, alone or
    together with the word beside it?"""
    others = [_base(t.word) for t in b]
    others += [x + y for x, y in zip(others, others[1:])]
    checked = {i for f in _number_facts(a, lang) for i in range(f.start, f.end)}      # by _changed_facts
    words = [_base(t.word) for t in a]
    for i, word in enumerate(words):
        if i in checked or not _is_content(word, lang) or word in lang.days or word in lang.months:
            continue
        tries = [word, *("".join(words[k:k + 2]) for k in (i - 1, i) if 0 <= k < len(words) - 1)]
        if not any(_sounds_like(x, y, known) or _sounds_like(y, x, known) for x in tries for y in others) \
                and not (mode == "grammar" and any(word in row and row & set(others) for row in _FORMS)):
            return False
    return True


def check(said: str, wrote: str, mode: str, language: str = "auto", known: Iterable[str] = ()) -> str:
    """"" when `wrote` may replace `said`, else a one-word reason.

    fix     misheard words only: a handful of words change
    grammar like fix, but endings, small words and punctuation may change too
    clean   words are only deleted: filler, repetitions, false starts, slips
    ramble  a free edit: reordered, condensed, turned into a list ("polish" too)
    custom  the user's own prompt, which may ask for a translation or a
            summary: only refusals and runaway answers are caught

    `known` are the spellings in the user's own vocabulary.
    """
    try:
        return _check(said, wrote, "ramble" if mode == "polish" else mode, language,
                      frozenset(w for term in known for w in (term.strip().lower(), *term.lower().split())))
    except Exception as e:  # noqa: BLE001 — a text it cannot read must not cost the dictation
        log.warning("guard failed (%s), keeping what was said", type(e).__name__)
        return "error"


def _check(said: str, wrote: str, mode: str, language: str, known: frozenset[str]) -> str:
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
    a, b = tokens(_spelled_out(said)), tokens(_spelled_out(_LIST_ITEM.sub("", wrote)))
    reason = _changed_facts(a, b, items, lang, known)
    if reason:
        return reason
    if language == "auto" and _unknown_not_changed(said, [t.word for t in a], [t.word for t in b]):
        return "negation"
    if mode == "ramble":
        if "?" in said and "?" not in wrote and not re.search(r"\b(right|you know)\?\s*$", said):
            return "answered"
        return "deleted_content" if _loses_content(a, b, lang) else ""

    # What numbers.py wrote as a digit does not become a word again.
    digits = {d for t in b for d in _digits(t.word)}
    kept = {f.value.strip("-%") for f in _number_facts(b, lang)}
    if mode != "grammar" and any(d in kept - digits for t in a for d in _digits(t.word)):
        return "numbers"
    if mode == "fix":
        before, after = said.split(), wrote.split()
        if before and abs(len(after) - len(before)) / len(before) > 0.2:
            return "wordcount"
        if difflib.SequenceMatcher(a=before, b=after).ratio() < 0.7:
            return "editratio"

    replaced = deleted = 0
    cues = cues_in(a, lang)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
            a=[t.word for t in a], b=[t.word for t in b], autojunk=False).get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert" and (mode == "clean" or not _heard_as(b[j1:j2], a[max(0, i1 - 1):i1 + 1], mode, lang, known)):
            return "inserted"
        if tag == "replace":
            replaced += max(i2 - i1, j2 - j1)
            if not (_heard_as(b[j1:j2], a[i1:i2], mode, lang, known)
                    and (_heard_as([t for i, t in enumerate(a[i1:i2], i1) if not any(c.start <= i < c.end for c in cues)],
                                   b[j1:j2], mode, lang, known)
                         or mode != "clean" and _may_delete(a, i1, i2, lang))):
                return "reworded"
        if tag == "delete":
            if not _may_delete(a, i1, i2, lang) and (
                    mode == "clean" or not _heard_as(a[i1:i2], b[max(0, j1 - 1):j1 + 1], mode, lang, known)):
                return "deleted_content"
            if not any(i1 <= c.start < i2 for c in cues):
                deleted += i2 - i1
    if mode != "clean":
        return ""
    if replaced > max(3, int(0.15 * len(a))):
        return "reworded"
    return "overdeleted" if deleted > 0.5 * len(a) else ""   # "I really like you" is all filler
