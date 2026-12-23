"""Convert spoken number words to digits in transcribed text.

English only for v1. Handles cardinals up to 999,999,999, decimals,
percentages, and basic ordinals. Zero external dependencies.
"""
from __future__ import annotations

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


# "At one point five people left": a moment, not 1.5. Unless a unit follows
# ("at one point five percent"), the sentence ends there, or it can't be a
# count ("the one point zero release").
_A_POINT_IN_TIME = {"at", "this", "that", "the"}


def _match_decimal(words: list[str], i: int) -> tuple[str, int] | None:
    """A spoken decimal at words[i] ("two point five", "zero point zero five",
    "one point twenty five percent"): (its digits, words consumed), or None.
    More points make a version: "one point two point three" → "1.2.3"."""
    def clean(k: int) -> str:
        return words[k].lower().rstrip(_PUNCT) if k < len(words) else ""

    def open_at(k: int) -> bool:    # words[k] is there, and no punctuation ends it
        return k < len(words) and words[k][-1:] not in _PUNCT

    # The whole part: number words right up to "point".
    j = i
    while open_at(j) and _is_number_word(clean(j)):
        j += 1
    if j == i or not open_at(j) or clean(j) != "point":
        return None
    if j == i + 1 and clean(i) in _ONES:
        out = str(_ONES[clean(i)])
    else:
        out = convert_numbers(" ".join(words[i:j]))
        if not out.replace(",", "").isdigit():
            return None     # several numbers, or "five million point …"
    parts = 0
    while open_at(j) and clean(j) == "point":
        digits, k = "", j + 1
        while _ONES.get(clean(k), 10) < 10 or clean(k) in ("oh", "o"):
            digits += str(_ONES.get(clean(k), 0))
            k += 1
            if not open_at(k - 1):
                break
        if not digits:      # "point twenty five", "point fifteen"
            tens = clean(k)
            if tens in _TENS:
                units = _ONES.get(clean(k + 1), 0) if open_at(k) else 0
                digits, k = (str(_TENS[tens] + units), k + 2) if 1 <= units <= 9 \
                    else (str(_TENS[tens]), k + 1)
            elif tens in _ONES:
                digits, k = str(_ONES[tens]), k + 1
        if not digits:
            break           # "two point plan", "two points"
        out += "." + digits
        parts, j = parts + 1, k
        if not open_at(j - 1):
            break
    if not parts:
        return None
    if (parts == 1 and out.startswith("1.") and out[2] != "0" and i and words[i - 1].lower() in _A_POINT_IN_TIME
            and open_at(j - 1) and j < len(words)
            and clean(j) != "percent" and clean(j) not in _SCALES):
        return None
    end = words[j - 1]
    out += end[len(end.rstrip(_PUNCT)):]
    if open_at(j - 1) and clean(j) == "percent":
        out += "%" + words[j][len("percent"):]
        j += 1
    return out, j - i


def convert_numbers(text: str, language: str = "en") -> str:
    """Replace spoken number words with digits in text.

    Compounds and anything ten or above become digits ("twenty five" → "25",
    "three hundred" → "300", "tenth" → "10th"), as do decimals ("two point
    five" → "2.5") and percentages ("five percent" → "5%"); a lone zero–nine or first–ninth is left as a word.
    Only processes English. Other languages pass through unchanged.
    """
    if language not in ("en", "auto"):
        return text
    if not text:
        return text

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
                        if last_category == "scale" and (
                                _is_number_word(nxt) or _ends_compound_ordinal(nxt, last_category)):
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
                            and not (cat == "ones" and last_category == "tens"):
                        break
                    num_words.append(w)
                    last_category = cat
                    j += 1
                    if words[j - 1][-1:] in ".,;:?!":
                        break  # punctuation ends the number: "twenty. Thirty…"
                elif _ends_compound_ordinal(w, last_category):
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

    return " ".join(result)


def _ends_compound_ordinal(word: str, last_category: str | None) -> bool:
    """An ordinal that can close a compound after tens/scale ("twenty fifth").
    Not "second": "a thirty second clip" is a duration far more often."""
    return (word in _ORDINAL_WORDS and word != "second"
            and last_category in ("tens", "scale") and _ORDINAL_WORDS[word][0] < 10)


def _is_number_word_at(words: list[str], idx: int) -> bool:
    """Check if word at index is a number word."""
    if idx >= len(words):
        return False
    return _is_number_word(words[idx].lower().rstrip(".,;:?!"))
