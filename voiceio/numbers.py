"""Convert spoken number words to digits in transcribed text.

English only for v1. Handles cardinals up to 999,999,999, decimals,
percentages, and basic ordinals. Zero external dependencies.
"""
from __future__ import annotations

import re

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19,
}

_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

_SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "million": 1_000_000,
    "billion": 1_000_000_000,
}

# Written as "<n> million", the way people write them.
_WORDY_SCALES = {"million", "billion"}

_ALL_NUMBER_WORDS = set(_ONES) | set(_TENS) | set(_SCALES) | {"and", "a"}

_ORDINAL_SUFFIXES = {
    1: "st", 2: "nd", 3: "rd", 21: "st", 22: "nd", 23: "rd",
    31: "st", 32: "nd", 33: "rd",
}

_ORDINAL_WORDS = {
    "first": (1, "st"), "second": (2, "nd"), "third": (3, "rd"),
    "fourth": (4, "th"), "fifth": (5, "th"), "sixth": (6, "th"),
    "seventh": (7, "th"), "eighth": (8, "th"), "ninth": (9, "th"),
    "tenth": (10, "th"), "eleventh": (11, "th"), "twelfth": (12, "th"),
    "thirteenth": (13, "th"), "fourteenth": (14, "th"),
    "fifteenth": (15, "th"), "sixteenth": (16, "th"),
    "seventeenth": (17, "th"), "eighteenth": (18, "th"),
    "nineteenth": (19, "th"), "twentieth": (20, "th"),
    "thirtieth": (30, "th"), "fortieth": (40, "th"),
    "fiftieth": (50, "th"), "sixtieth": (60, "th"),
    "seventieth": (70, "th"), "eightieth": (80, "th"),
    "ninetieth": (90, "th"), "hundredth": (100, "th"),
    "thousandth": (1000, "th"), "millionth": (1_000_000, "th"),
}


def _ordinal_suffix(n: int) -> str:
    """Return ordinal suffix for a number."""
    if 11 <= (n % 100) <= 13:
        return "th"
    return _ORDINAL_SUFFIXES.get(n % 10, "th")


def _words_to_number(words: list[str]) -> int | None:
    """Convert a list of number words to an integer.

    Handles: "three hundred forty two" → 342
             "two thousand five hundred" → 2500
             "a hundred" → 100
    """
    if not words:
        return None

    result = 0
    current = 0

    for word in words:
        low = word.lower()

        if low == "and":
            continue

        if low == "a":
            current = 1
            continue

        if low in _ONES:
            current += _ONES[low]
        elif low in _TENS:
            current += _TENS[low]
        elif low == "hundred":
            current = (current or 1) * 100
        elif low == "thousand":
            current = (current or 1) * 1000
            result += current
            current = 0
        elif low == "million":
            current = (current or 1) * 1_000_000
            result += current
            current = 0
        elif low == "billion":
            current = (current or 1) * 1_000_000_000
            result += current
            current = 0
        else:
            return None

    return result + current


def _is_number_word(word: str) -> bool:
    """Check if a word is part of a number expression."""
    return word.lower() in _ALL_NUMBER_WORDS


# Lone zero–nine and first–ninth stay words, as style guides (AP, Chicago)
# and Whisper itself write them. Converting them did more harm than good on
# real dictation: "one" is mostly a pronoun ("no one", "this one" → "no 1")
# and "second" a unit of time ("wait a second" → "wait a 2nd").
_SPELLED_OUT_BELOW = 10


_CENTURIES = {"eighteen": 18, "nineteen": 19, "twenty": 20}
_PUNCT = ".,;:?!"


def _match_year(words: list[str], i: int) -> tuple[int, int] | None:
    """A spoken year at words[i] ("nineteen ninety nine", "twenty twenty five",
    "twenty oh five"): (year, words consumed), or None. Without this the two
    halves read as separate numbers ("19 99")."""
    def clean(k: int) -> str:
        return words[k].lower().rstrip(_PUNCT) if k < len(words) else ""

    def ends(k: int) -> bool:     # punctuation closes the number at word k
        return words[k][-1:] in _PUNCT

    century = _CENTURIES.get(clean(i))
    if "score" in (clean(k) for k in range(max(0, i - 4), i)):
        return None     # "the score was twenty ten"
    if century is None or ends(i) or i + 1 >= len(words):
        return None
    nxt = clean(i + 1)
    if nxt in ("oh", "o") and not ends(i + 1) and _ONES.get(clean(i + 2), 0) in range(1, 10):
        return century * 100 + _ONES[clean(i + 2)], 3
    if 10 <= _ONES.get(nxt, 0) <= 19:
        return century * 100 + _ONES[nxt], 2
    if nxt in _TENS:
        if not ends(i + 1) and _ONES.get(clean(i + 2), 0) in range(1, 10):
            return century * 100 + _TENS[nxt] + _ONES[clean(i + 2)], 3
        return century * 100 + _TENS[nxt], 2
    return None


def _cardinal(words: list[str]) -> int | None:
    """The one number that all of `words` spell ("a hundred and two" → 102),
    or None: "one two" and "nineteen ninety" are two."""
    total, part, room, below = 0, None, 100, 10 ** 12
    for k, w in enumerate(words):
        if w == "and" and 0 < k < len(words) - 1 and words[k - 1] in _SCALES:
            continue
        if w == "a" and k == 0:
            part, room = 1, 0
        elif w in _ONES or w in _TENS:
            n = _ONES.get(w, _TENS.get(w))
            if n >= room or (n == 0 and len(words) > 1):
                return None
            part, room = (part or 0) + n, 10 if w in _TENS else 0
        elif w == "hundred" and part and part < 100:
            part, room = part * 100, 100
        elif w in _SCALES and w != "hundred" and part and part < 1000 and _SCALES[w] < below:
            below = _SCALES[w]
            total, part, room = total + part * below, None, 100
        else:
            return None
    if not words or words == ["a"] or (part or 0) >= below:
        return None
    return total + (part or 0)


def _one_number(words: list[str]) -> list[str]:
    """The first of the numbers in `words`: "one hundred and two hundred" is a
    hundred and then two hundred, not 10,200. [] if they can't be told apart."""
    def valid(part: list[str]) -> bool:
        return _cardinal(["one", *part] if part[0] in _SCALES else part) is not None

    if valid(words):
        return words
    for k in (k for k, w in enumerate(words) if w == "and" and k):
        if words[k + 1:k + 2] and words[k + 1] not in _SCALES and valid(words[:k]) and valid(words[k + 1:]):
            return words[:k]
    for k in range(len(words) - 1, 0, -1):
        rest = words[k + 1:] if words[k] == "and" else words[k:]
        if rest and words[k - 1] != "and" and rest[0] not in _SCALES and valid(words[:k]) and (
                _one_number(rest)):
            return words[:k]
    return []


def _in_words(n: int) -> list[str]:
    """25 → ["twenty", "five"], for 1 to 999."""
    out = [_NAMES[n // 100], "hundred"] if n >= 100 else []
    n %= 100
    if n >= 20:
        out.append(_NAMES[n - n % 10])
        n %= 10
    return out + ([_NAMES[n]] if n else [])


_NAMES = {n: w for w, n in (*_ONES.items(), *_TENS.items())}
_DIGITS = re.compile(r"\d{1,3}(?:\.\d+)?")


def _match_mixed(words: list[str], i: int) -> tuple[str, int] | None:
    """A number that begins in digits and goes on in words ("2 hundred and
    fifty", "1.5 thousand"): (what to write, words consumed). As said if it is
    unclear, since half of it is another number: "2 150"."""
    if i + 1 >= len(words) or not words[i][-1:].isdigit():
        return None
    said: list[str] = []
    j = i
    while j < len(words) and (j == i or words[j - 1][-1:] not in _PUNCT):
        w = words[j].lower().rstrip(_PUNCT)
        if j == i or _DIGITS.fullmatch(w):
            if j > i and said[-1] not in _SCALES:
                break
            whole = w.isdigit() and 0 < int(w) < 1000
            said += _in_words(int(w)) if whole else [w]
        elif w in _SCALES or w in _ONES or w in _TENS:
            said.append(w)
        elif w == "and" and said[-1] in _SCALES and j + 1 < len(words) and (
                words[j + 1].lower().rstrip(_PUNCT) in (*_ONES, *_TENS)):
            said.append(w)
        else:
            break
        j += 1
    scales = [w for w in said if w in _SCALES]
    if words[i + 1].lower().rstrip(_PUNCT) not in _SCALES:
        return None
    end = words[j - 1][len(words[j - 1].rstrip(_PUNCT)):]
    as_said = " ".join(words[i:j]), j - i
    if j == i + 2 and (scales[0] in _WORDY_SCALES or _bare_hundred(words, i)):
        return as_said      # "2 million"; "page 5 hundred words"
    if j == i + 2 and _DIGITS.fullmatch(words[i]) and "." in words[i]:
        whole, _, part = words[i].partition(".")
        zeros = len(str(_SCALES[scales[0]])) - 1
        if len(part) > zeros:
            return as_said
        n = int(whole + part.ljust(zeros, "0"))
    else:
        first = _one_number(said)
        n = _cardinal(said) if first == said else None
        if n is None:
            return as_said
    return (f"{n:,}" if n >= 10_000 else str(n)) + end, j - i


def _bare_hundred(words: list[str], i: int) -> bool:
    """"page 5 hundred words": the digits belong to the word before them."""
    return i > 0 and words[i - 1].lower() in _LABELS


_LABELS = {"page", "chapter", "room", "number", "step", "section", "line", "version", "part"}


def _digit_string(words: list[str]) -> str:
    """"zero five" → "05"; "" if there is anything but digits."""
    digits = ["0" if w in ("oh", "o") else str(_ONES.get(w, "")) for w in words]
    return "".join(digits) if all(len(d) == 1 for d in digits) else ""


def _below_1000(words: list[str]) -> str:
    n = _cardinal(words)
    return str(n) if n is not None and n < 1000 and words[0] != "a" else ""


def _dotted(groups: list[list[str]]) -> str:
    """"one point two point three" → "1.2.3", or "" if a part is unclear."""
    first, rest = _below_1000(groups[0]), [_digit_string(g) or _below_1000(g) for g in groups[1:]]
    if first and all(rest):
        return ".".join([first, *rest])
    if len(groups) == 4:    # an address: "one nine two", "one sixty eight"
        parts = [_digit_string(g) or _below_1000(g)
                 or (_digit_string(g[:1]) and _digit_string(g[:1]) + _below_1000(g[1:]).rjust(2, "x"))
                 for g in groups]
        if all(x.isdigit() and int(x) <= 255 for x in parts):
            return ".".join(parts)
    return ""


def _match_decimal(words: list[str], i: int) -> tuple[str, int] | None:
    """The number with a "point" in it at words[i]: (what to write, words
    consumed), or None if there is none. "two point five" → "2.5", "two point
    five thousand" → "2500", "one point two point three" → "1.2.3". Half a
    number is worse than none: unless all of it is clear, it stays in words."""
    def clean(k: int) -> str:
        return words[k].lower().rstrip(_PUNCT) if k < len(words) else ""

    def open_at(k: int) -> bool:    # words[k] is there, and no punctuation ends it
        return k < len(words) and words[k][-1:] not in _PUNCT

    # Everything that may belong to it, split at each "point".
    groups: list[list[str]] = [[]]
    last_and = 0
    j = i
    while j == i or open_at(j - 1):
        w = clean(j)
        if w == "point" and groups[0]:
            groups.append([])
        elif (w in _ONES or w in _TENS or w in _SCALES
                or (w in ("oh", "o") and j > i)
                or (w == "a" and j == i and clean(i + 1) in _SCALES)):
            groups[-1].append(w)
        elif (w == "and" and j > i and (clean(j - 1) == "hundred"
                              or (clean(j - 1) in _SCALES and len(groups) == 1))
                and (clean(j + 1) in _ONES or clean(j + 1) in _TENS) and open_at(j)):
            groups[-1].append(w)
            if clean(j - 1) != "hundred":
                last_and = j
        else:
            break
        j += 1
    while groups and not groups[-1]:    # "two point plan"
        groups.pop()
        j -= 1
    if len(groups) < 2:
        return None

    as_said = " ".join(words[i:j]), j - i
    end = words[j - 1][len(words[j - 1].rstrip(_PUNCT)):]
    goes_on = not end and j < len(words)
    percent = goes_on and clean(j) == "percent"
    before = words[i - 1].lower() if i else ""
    if before == "point":
        return as_said
    if len(groups) > 2:
        out = _dotted(groups)
        if not out or (before == "at" and groups[0] == ["one"] and goes_on):
            return as_said
        return out + end, j - i

    # "At one point five people left": a moment, not 1.5. Unless a unit
    # follows ("at one point five percent"), the sentence ends there, or it
    # can't be a count ("the one point zero release").
    whole, rest = groups
    # "At one point five, maybe six, people were waiting": so is this.
    aside = before == "at" and end == "," and j < len(words)
    moment = (before in ("at", "this", "that", "the") and whole == ["one"]
              and rest[0] not in ("zero", "oh", "o") and (goes_on or aside) and not percent)
    scale = rest[-1] if rest[-1] in _SCALES and rest[-1] != "hundred" else ""
    spoken = rest[:-1] if scale else rest
    digits = _digit_string(spoken)
    if not digits and len(_below_1000(spoken) if spoken else "") == 2:
        digits = _below_1000(spoken)        # "point twenty five"
    n = _cardinal(whole)
    if not digits or n is None:
        return None if moment else as_said
    if moment and not scale:
        return None
    if moment and before == "at":       # 1.5 million, or then five million?
        return as_said
    if n >= (1000 if scale else 1_000_000):
        if scale and last_and:      # "five million and two point five million"
            return convert_numbers(" ".join(words[i:last_and])), last_and - i
        return as_said
    if scale == "thousand":
        if len(digits) > 3:
            return as_said
        n, digits, scale = int(f"{n}{digits:0<3}"), "", ""
    out = (f"{n:,}" if n >= 10_000 else str(n)) + (f".{digits}" if digits else "")
    if scale:
        out += f" {scale}"
    if percent and rest[-1] not in _SCALES:
        return out + "%" + words[j][len("percent"):], j - i + 1
    return out + end, j - i


def convert_numbers(text: str, language: str = "en") -> str:
    """Replace spoken number words with digits in text.

    Compounds and anything ten or above become digits ("twenty five" → "25",
    "three hundred" → "300", "tenth" → "10th"), as do decimals ("two point
    five" → "2.5") and percentages ("five percent" → "5%"); a lone zero–nine
    or first–ninth is left as a word.
    Only processes English. Other languages pass through unchanged.
    """
    if not text or language not in ("en", "auto", ""):
        return text

    words = text.split()
    for word in {w.strip(".,;:!?").lower() for w in words} & {"ten", "eleven"}:
        from voiceio.wordfreq import is_the_english_word
        if not is_the_english_word(word, text, language):
            return text
    return "".join(_convert_line(line) for line in re.split(r"(\n+)", text))


_HYPHENED = re.compile(rf"\b({'|'.join(_TENS)})-({'|'.join(list(_ONES)[1:10])})(?![\w-])", re.I)


def _convert_line(text: str) -> str:
    # "twenty-five thousand" is one number. By itself "twenty-five" stays.
    apart = text
    for m in reversed(list(_HYPHENED.finditer(text))):
        after = text[m.end():].split()
        ahead = text[:m.start()].split()[-2:]
        if ahead[-1:] == ["and"]:       # "one hundred and twenty-five"
            ahead = ahead[:1]
        around = ahead[-1:] + after[:1]
        if after[:1] == ["point"] and after[1:2] and after[1].lower().rstrip(_PUNCT) not in _ONES:
            continue        # "a twenty-five point plan"
        if any(w.lower().rstrip(_PUNCT) in _NEAR_A_NUMBER for w in around):
            apart = f"{apart[:m.start()]}{m[1]} {m[2]}{apart[m.end():]}"
    out = _convert(apart)
    if apart == text or out == apart:
        return text if out == apart else out
    for m in _HYPHENED.finditer(text):      # one that stayed in words
        out = out.replace(f"{m[1]} {m[2]}", m[0])
    return out


_NEAR_A_NUMBER = {*_ONES, *_TENS, *_SCALES, "point", "percent"} - {"one"}


_SOME = {"few", "several", "many", "couple", "some", "of", "half"}


def _convert(text: str) -> str:
    words = text.split()
    result: list[str] = []
    i = 0

    while i < len(words):
        decimal = _match_decimal(words, i)
        if decimal is not None:
            digits, used = decimal
            result.append(digits)
            i += used
            continue

        mixed = _match_mixed(words, i)
        if mixed is not None:
            result.append(mixed[0])
            i += mixed[1]
            continue

        year = _match_year(words, i)
        if year is not None:
            value, used = year
            last = words[i + used - 1]
            result.append(f"{value}{last[len(last.rstrip(_PUNCT)):]}")
            i += used
            continue

        # Check for ordinal words (standalone like "first", "twentieth")
        low = words[i].lower().rstrip(".,;:?!")
        trailing_punct = words[i][len(low):] if len(words[i]) > len(low) else ""

        if low in _ORDINAL_WORDS and not _is_number_word_at(words, i + 1):
            val, suffix = _ORDINAL_WORDS[low]
            result.append(words[i] if val < _SPELLED_OUT_BELOW else f"{val}{suffix}{trailing_punct}")
            i += 1
            continue

        # Check for "a hundred/thousand/million" pattern
        if low == "a" and i + 1 < len(words):
            next_w = words[i + 1].lower().rstrip(".,;:?!")
            if next_w in _SCALES:
                low = next_w  # fall through to number collection

        # "a few hundred", "$2 hundred": part of a number, or of none.
        if low in ("hundred", "thousand") and i and words[i][:1] != "a" and (
                words[i - 1].lower() in _SOME or words[i - 1][-1:].isdigit()):
            result.append(words[i])
            i += 1
            continue

        # Collect consecutive number words
        if _is_number_word(low) and low != "a" and low != "and":
            num_words = []
            last_category = None  # "ones", "tens", "scale"
            j = i
            while j < len(words):
                w = words[j].lower().rstrip(".,;:?!")
                if _is_number_word(w):
                    # "a" only valid as "a hundred", "a thousand" etc.
                    if w == "a" and j > i:
                        break
                    if w == "a" and j == i:
                        # "a" at start: only if followed by scale word
                        if j + 1 < len(words) and words[j + 1].lower().rstrip(".,;:?!") in _SCALES:
                            num_words.append(w)
                            last_category = "ones"
                            j += 1
                            continue
                        break
                    if w == "and":
                        # "and" only valid between number parts
                        nxt = words[j + 1].lower().rstrip(".,;:?!") if j + 1 < len(words) else ""
                        # …and only after a scale: "hundred and forty", never
                        # "fifteen and twenty" (two numbers, not 35).
                        if last_category == "scale" and not _match_year(words, j + 1) and (
                                _is_number_word(nxt) or _ends_compound_ordinal(words, j + 1, last_category)):
                            num_words.append(w)
                            j += 1
                            continue
                        break
                    # Two consecutive ones-words = separate numbers
                    # e.g. "one two three" should NOT become 6
                    # But "twenty three", "one hundred", "thirteen thousand" are valid
                    cat = "scale" if w in _SCALES else ("tens" if w in _TENS else "ones")
                    # "one two" and "twenty thirty" / "nineteen ninety" are
                    # separate numbers, not sums.
                    # "thousand million" would mis-sum: stop. Only "hundred" can
                    # multiply into a larger scale ("three hundred thousand").
                    if (cat == "scale" and num_words and num_words[-1] in _SCALES
                            and num_words[-1] != "hundred"
                            and _SCALES[w] > _SCALES[num_words[-1]]):
                        break
                    if cat in ("ones", "tens") and last_category in ("ones", "tens") \
                            and not (cat == "ones" and last_category == "tens"
                                     and 0 < _ONES[w] < 10):
                        break       # "forty fifteen" is a score
                    num_words.append(w)
                    last_category = cat
                    j += 1
                    if words[j - 1][-1:] in ".,;:?!":
                        break  # punctuation ends the number: "twenty. Thirty…"
                elif _ends_compound_ordinal(words, j, last_category, i):
                    # "twenty fifth", "hundred and first": the ordinal ends it
                    num_words.append(w)
                    j += 1
                    break
                else:
                    break

            # A trailing "and" that no number followed belongs to the sentence:
            # "one and two" must not swallow it.
            while num_words and num_words[-1] == "and":
                num_words.pop()
                j -= 1

            plain = [w for w in num_words if w not in _ORDINAL_WORDS]
            if plain and plain[-1] == "and":
                plain.pop()
            if plain and (first := _one_number(plain)) != plain:
                if not first:       # half of it would be a wrong number
                    result.extend(words[i:j])
                    i = j
                    continue
                num_words, j = first, i + len(first)

            if num_words:
                # Check for trailing "percent"
                percent = False
                if j < len(words) and words[j].lower().rstrip(".,;:?!") == "percent":
                    percent = True
                    trail_p = words[j][len("percent"):]
                    j += 1
                else:
                    trail_p = ""

                # Capture trailing punctuation from the last number word
                last_raw = words[j - 1 - (1 if percent else 0)]
                last_clean = last_raw.lower().rstrip(".,;:?!")
                num_trailing = last_raw[len(last_clean):] if not percent else ""

                # Check for ordinal ending
                ordinal = False
                if num_words and num_words[-1] in _ORDINAL_WORDS:
                    val, suffix = _ORDINAL_WORDS[num_words[-1]]
                    # Convert preceding words + ordinal value
                    if len(num_words) > 1:
                        base = _words_to_number(num_words[:-1])
                        if base is not None:
                            n = base + val
                            result.append(f"{n}{_ordinal_suffix(n)}{num_trailing}")
                            i = j
                            ordinal = True
                    if not ordinal:
                        lone_small = len(num_words) == 1 and val < _SPELLED_OUT_BELOW
                        result.append(words[i] if lone_small else f"{val}{suffix}{num_trailing}")
                        i = j
                        ordinal = True

                if (not ordinal and num_words[-1] in _WORDY_SCALES and not percent
                        and not any(w in ("thousand", *_WORDY_SCALES) for w in num_words[:-1])):
                    # "five million" → "5 million", not "5000000"; "a million"
                    # stays as said.
                    lead = num_words[:-1]
                    lead_n = _words_to_number(lead) if lead and lead != ["a"] else None
                    if lead_n is not None:
                        result.append(f"{lead_n} {num_words[-1]}{num_trailing}")
                    else:
                        result.extend(words[i:j])
                    i = j
                    continue

                if not ordinal:
                    num = _words_to_number(num_words)
                    if (num is not None and not percent and num < _SPELLED_OUT_BELOW
                            and len([w for w in num_words if w not in ("and", "a")]) == 1):
                        num = None  # a lone zero–nine stays a word
                    if num is not None:
                        # Separators from five digits: "2,300,000", but "2500".
                        s = f"{num:,}" if num >= 10_000 else str(num)
                        if percent:
                            s += "%" + trail_p
                        else:
                            s += num_trailing
                        result.append(s)
                        i = j
                    else:
                        result.append(words[i])
                        i += 1
                continue

        result.append(words[i])
        i += 1

    if result == words:
        return text     # its line breaks and special spaces too
    return " ".join(result)


_COUNTED = {"graders", "cousins", "responders", "timers", "parties"}
_KIND = {"class", "aid", "party", "degree", "grade", "grader", "cousin"}


def _ends_compound_ordinal(words: list[str], k: int, last_category: str | None,
                           start: int | None = None) -> bool:
    """An ordinal that can close a compound after tens/scale ("twenty fifth").
    Not "second": "a thirty second clip" is a duration far more often. Nor in
    "thirty first graders", "twenty first class tickets"."""
    word = words[k].lower().rstrip(_PUNCT) if k < len(words) else ""
    if (word not in _ORDINAL_WORDS or word == "second"
            or last_category not in ("tens", "scale") or _ORDINAL_WORDS[word][0] >= 10):
        return False
    noun = words[k + 1].lower().rstrip(_PUNCT) if k + 1 < len(words) else ""
    the = start and words[start - 1].lower() in ("the", "this", "that", "our", "my", "your", "a")
    return words[k][-1:] in _PUNCT or not (noun in _COUNTED or (noun in _KIND and not the))


def _is_number_word_at(words: list[str], idx: int) -> bool:
    """Check if word at index is a number word."""
    if idx >= len(words):
        return False
    return _is_number_word(words[idx].lower().rstrip(".,;:?!"))
