"""Tests for number word to digit conversion."""
from __future__ import annotations

import random
from decimal import Decimal

import pytest

from voiceio.numbers import convert_numbers


class TestBasicCardinals:
    def test_single_digits(self):
        assert convert_numbers("I have five cats") == "I have five cats"  # lone 0-9: words

    def test_teens(self):
        assert convert_numbers("she is thirteen") == "she is 13"

    def test_tens(self):
        assert convert_numbers("about twenty people") == "about 20 people"

    def test_compound(self):
        assert convert_numbers("twenty five dollars") == "25 dollars"

    def test_hundred(self):
        assert convert_numbers("three hundred people") == "300 people"

    def test_hundred_and(self):
        assert convert_numbers("three hundred and forty two") == "342"

    def test_thousand(self):
        assert convert_numbers("two thousand") == "2000"

    def test_large(self):
        assert convert_numbers("two thousand five hundred") == "2500"

    def test_a_hundred(self):
        assert convert_numbers("a hundred people") == "100 people"

    def test_a_thousand(self):
        assert convert_numbers("a thousand times") == "1000 times"

    def test_zero(self):
        assert convert_numbers("zero issues") == "zero issues"


class TestPercentages:
    def test_basic_percent(self):
        assert convert_numbers("twenty five percent") == "25%"

    def test_hundred_percent(self):
        assert convert_numbers("one hundred percent") == "100%"


class TestOrdinals:
    def test_first(self):
        assert convert_numbers("the first time") == "the first time"

    def test_second(self):
        assert convert_numbers("wait a second") == "wait a second"

    def test_third(self):
        assert convert_numbers("the third option") == "the third option"

    def test_fifth(self):
        assert convert_numbers("the twenty fifth element") == "the 25th element"

    def test_pronoun_one_is_not_a_number(self):
        assert convert_numbers("no one knows which one") == "no one knows which one"

    def test_small_percent_still_converts(self):
        assert convert_numbers("five percent") == "5%"

    def test_compound_ordinal(self):
        assert convert_numbers("on the twenty first") == "on the 21st"
        assert convert_numbers("the hundred and first") == "the 101st"
        assert convert_numbers("a thirty second clip") == "a 30 second clip"

    def test_millions_read_like_writing(self):
        assert convert_numbers("five million users") == "5 million users"
        assert convert_numbers("a million times") == "a million times"
        assert convert_numbers("twenty five billion.") == "25 billion."
        assert convert_numbers("two million three hundred thousand") == "2,300,000"
        assert convert_numbers("forty thousand") == "40,000"

    def test_separate_numbers_are_not_summed(self):
        assert convert_numbers("twenty, thirty, forty") == "20, 30, 40"
        assert convert_numbers("I have twenty. Thirty more came") == "I have 20. 30 more came"
        assert convert_numbers("one hundred, two hundred") == "100, 200"
        assert convert_numbers("one billion two million") == "1,002,000,000"
        assert convert_numbers("one thousand million") == "1000 million"

    def test_spoken_years(self):
        assert convert_numbers("back in nineteen ninety nine.") == "back in 1999."
        assert convert_numbers("in twenty twenty five we") == "in 2025 we"
        assert convert_numbers("twenty oh five") == "2005"
        assert convert_numbers("nineteen eleven") == "1911"
        assert convert_numbers("twenty, twenty") == "20, 20"   # punctuation: two numbers
        assert convert_numbers("twenty people") == "20 people"

    def test_tenth_converts(self):
        assert convert_numbers("the tenth time") == "the 10th time"

    def test_twentieth(self):
        assert convert_numbers("the twentieth century") == "the 20th century"


class TestEdgeCases:
    def test_no_numbers(self):
        assert convert_numbers("hello world") == "hello world"

    def test_empty(self):
        assert convert_numbers("") == ""

    def test_non_english(self):
        assert convert_numbers("trois cent", language="fr") == "trois cent"

    def test_mixed(self):
        assert convert_numbers("I ate thirteen tacos and five burritos") == "I ate 13 tacos and five burritos"

    def test_number_with_trailing_punct(self):
        result = convert_numbers("I have fifteen.")
        assert result == "I have 15."

    def test_preserves_non_number_words(self):
        assert convert_numbers("the quick brown fox") == "the quick brown fox"

    def test_and_between_separate_numbers_is_kept(self):
        assert convert_numbers("one and two") == "one and two"
        assert convert_numbers("fifteen and twenty") == "15 and 20"

    def test_and_not_consumed_alone(self):
        # "and" alone shouldn't be consumed as a number word
        assert convert_numbers("bread and butter") == "bread and butter"


class TestPipeline:
    """Test that numbers work after cleanup (capitalized text)."""
    def test_capitalized_input(self):
        assert convert_numbers("Twenty Five Percent") == "25%"

    def test_sentence(self):
        result = convert_numbers("There are three hundred people here")
        assert result == "There are 300 people here"


class TestDecimals:
    def test_decimals(self):
        assert convert_numbers("two point five") == "2.5"
        assert convert_numbers("It is zero point zero five.") == "It is 0.05."
        assert convert_numbers("Two Point Five, please") == "2.5, please"
        assert convert_numbers("three point one four one five") == "3.1415"
        assert convert_numbers("twenty five point five") == "25.5"
        assert convert_numbers("one hundred and two point five") == "102.5"
        assert convert_numbers("one point twenty five") == "1.25"
        assert convert_numbers("a hundred point five") == "100.5"

    def test_with_a_unit(self):
        assert convert_numbers("up two point five percent.") == "up 2.5%."
        assert convert_numbers("two point five million users") == "2.5 million users"
        assert convert_numbers("a ten point five inch screen") == "a 10.5 inch screen"

    def test_with_a_scale(self):
        for said, written in (
                ("Two point five thousand people", "2500 people"),
                ("twelve point three four five thousand", "12,345"),
                ("one point five million and two point five million", "1.5 million and 2.5 million"),
                ("five million and two point five million", "5 million and 2.5 million"),
                ("the one point five million users", "the 1.5 million users"),
                ("at one point two hundred people left", "at one point 200 people left"),
                ("a two point five point lead", "a 2.5 point lead")):
            assert convert_numbers(said) == written

    def test_an_address_is_whole(self):
        for said in ("one nine two point one six eight point zero point one",
                     "one hundred ninety two point one hundred sixty eight point zero point one",
                     "one hundred and ninety two point one hundred and sixty eight point oh point one",
                     "one ninety two point one sixty eight point zero point one"):
            assert convert_numbers(f"Ping {said}.") == "Ping 192.168.0.1."

    def test_what_is_not_clear_stays_in_words(self):
        for text in ("one two point five", "one nine nine nine point one", "two point five hundred",
                     "one three two point four point one", "nineteen ninety nine point five",
                     "nine nine nine point one point one point one", "two point five twenty",
                     "at one point five million people watched", "five million two point five million",
                     "one point two point three million", "two point one two three four thousand",
                     "at one point two point five million left", "two point five million two"):
            assert convert_numbers(text) == text

    def test_versions(self):
        assert convert_numbers("version one point two point three") == "version 1.2.3"
        assert convert_numbers("one point twenty eight point zero") == "1.28.0"
        assert convert_numbers("two point oh") == "2.0"
        assert convert_numbers("the one point zero release") == "the 1.0 release"

    def test_point_as_a_word(self):
        for text in ("the point is", "The point is five people left",
                     "at this point five people left", "at one point five people left",
                     "the two point plan", "two points five", "two point. Five more",
                     "two, point five", "that is one point", "point five"):
            assert convert_numbers(text) == text
        assert convert_numbers("priced at one point five.") == "priced at 1.5."
        assert convert_numbers("at one point five percent") == "at 1.5%"

    def test_dates_stay(self):
        assert convert_numbers("in twenty twenty five we") == "in 2025 we"
        assert convert_numbers("on the twenty fifth of May") == "on the 25th of May"

    def test_other_languages_pass(self):
        assert convert_numbers("two point five", language="es") == "two point five"


# ── any number with a "point" keeps its value, or stays in words ─────────

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _spell(n: int, with_and: bool = False) -> str:
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            rest = _spell(n % size, with_and) if n % size else ""
            joint = " and " if with_and and n % size < 100 else " "
            return f"{_spell(n // size, with_and)} {name}" + (joint + rest if rest else "")
    if n < 20:
        return _ONES[n]
    return _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")


def _digits(rng, text: str) -> str:
    return " ".join(rng.choice(["zero", "oh"]) if d == "0" else _ONES[int(d)] for d in text)


def _number(rng) -> tuple[str, str]:
    """(said, written)"""
    kind = rng.choice(["decimal", "scaled", "version", "address"])
    n = rng.randrange(rng.choice([10, 100, 1000, 100_000 if kind == "decimal" else 1000]))
    said = _spell(n, rng.random() < 0.5)
    if kind == "address":
        parts = [rng.randrange(256) for _ in range(4)]
        return " point ".join(rng.choice([_spell(p, rng.random() < 0.5), _digits(rng, str(p))
                                          if p >= 100 else _spell(p)]) for p in parts), \
            ".".join(map(str, parts))
    if kind == "version":
        parts = [rng.randrange(100) for _ in range(rng.choice([3, 5]))]
        return " point ".join(map(_spell, parts)), ".".join(map(str, parts))
    fraction = "".join(rng.choice("0123456789") for _ in range(rng.randrange(1, 4)))
    said += " point " + _digits(rng, fraction)
    whole = f"{n:,}" if n >= 10_000 else str(n)
    if kind == "decimal":
        return said, f"{whole}.{fraction}"
    scale = rng.choice(["thousand", "million", "billion"])
    if scale == "thousand":
        value = int(Decimal(f"{n}.{fraction}") * 1000)
        return f"{said} thousand", f"{value:,}" if value >= 10_000 else str(value)
    return f"{said} {scale}", f"{whole}.{fraction} {scale}"


def test_a_random_number_keeps_its_value_or_its_words():
    rng = random.Random(7)
    converted = 0
    for _ in range(4000):
        numbers = [_number(rng) for _ in range(rng.randrange(1, 4))]
        joint = rng.choice([" people and ", " or ", ", ", ". "])
        said = joint.join(["We counted " + numbers[0][0], *(s for s, _ in numbers[1:])]) + "."
        got = convert_numbers(said)[len("We counted "):-1].split(joint)
        assert len(got) == len(numbers), said
        for (words, written), out in zip(numbers, got):
            assert out in (words, written), said
            converted += out == written
    assert converted > 5000     # of about 8000: it is not all left in words


def test_random_number_words_are_never_half_converted():
    """No digits next to number words that could belong to them."""
    rng = random.Random(11)
    vocabulary = [*_ONES, *_TENS[2:], "hundred", "thousand", "million", "point", "point", "point",
                  "point", "and", "oh"]
    number_words = set(vocabulary) - {"and", "point"}
    for _ in range(20_000):
        said = " ".join(rng.choice(vocabulary) for _ in range(rng.randrange(3, 10)))
        out = convert_numbers(said).split()
        for k, token in enumerate(out):
            if "." not in token:
                continue
            after = out[k + 1:k + 2]
            if after in (["million"], ["billion"]):
                after = out[k + 2:k + 3]
            # An "oh" before it is a sigh.
            beside = [w for w in out[max(k - 1, 0):k] if w != "oh"] + after
            assert not any(w in number_words or w[0].isdigit() for w in beside), (said, out)
            assert out[max(k - 1, 0):k] != ["point"] or k == 1 or out[k - 2] == "and", (said, out)


@pytest.mark.parametrize("said, written", [
    ("I need between one hundred and two hundred dollars.", "I need between 100 and 200 dollars."),
    ("We sold between five thousand and ten thousand tickets.", "We sold between 5000 and 10,000 tickets."),
    ("one hundred two hundred", "100 200"),
    ("between one hundred and nineteen ninety", "between 100 and 1990"),
    ("one hundred and two people", "102 people"),
    ("three hundred and forty five and two hundred", "345 and 200"),
    ("two million three hundred thousand and fifty", "2,300,050"),
    ("a hundred and fifty", "150"),
    ("five hundred thousand", "500,000"),
    ("one hundred and twenty first", "121st"),
    ("She paid twenty-five thousand five hundred dollars.", "She paid 25,500 dollars."),
    ("I need 2 hundred and fifty dollars.", "I need 250 dollars."),
    ("The project costs 1.5 thousand dollars.", "The project costs 1500 dollars."),
    ("It costs 1.5 million dollars.", "It costs 1.5 million dollars."),
    ("2 million five hundred thousand people", "2,500,000 people"),
    ("2 million people", "2 million people"),
    ("25 thousand 5 hundred", "25,500"),
    ("$2 hundred", "$2 hundred"),
    ("a twenty-five point plan", "a twenty-five point plan"),
    ("I have twenty-five cats", "I have twenty-five cats"),
    ("twenty-five percent", "25%"),
    ("one hundred twenty-five", "125"),
    ("my twenty-five-year-old car", "my twenty-five-year-old car"),
    ("The score was forty fifteen.", "The score was 40 15."),
    ("The score was twenty zero.", "The score was 20 zero."),
    ("the score was twenty ten", "the score was 20 10"),
    ("in twenty ten we", "in 2010 we"),
    ("There were thirty first graders on the bus.", "There were 30 first graders on the bus."),
    ("I have twenty first cousins.", "I have 20 first cousins."),
    ("the twenty first century", "the 21st century"),
    ("the twenty first class of the year", "the 21st class of the year"),
    ("we bought twenty first class tickets", "we bought 20 first class tickets"),
    ("At one point five, maybe six, people were waiting.", "At one point five, maybe six, people were waiting."),
    ("It grew at one point five.", "It grew at 1.5."),
    ("Room twenty\nFive guests arrived.", "Room 20\nFive guests arrived."),
    ("Dinner for twenty.\nFive guests arrived.", "Dinner for 20.\nFive guests arrived."),
    ("Ten cuidado con el perro.", "Ten cuidado con el perro."),
    ("Ten paciencia.", "Ten paciencia."),
    ("Ten un buen día.", "Ten un buen día."),
    ("Ten people came.", "10 people came."),
    ("Ten patients came in.", "10 patients came in."),
    ("ten percent", "10%"),
    ("a few hundred people", "a few hundred people"),
    ("several thousand", "several thousand"),
    ("page 5 hundred words", "page 5 hundred words"),
    ("twenty twenty five", "2025"),
])
def test_two_numbers_never_become_one_and_half_of_one_is_none(said, written):
    language = "auto" if said.startswith("Ten") else "en"
    assert convert_numbers(said, language) == written


@pytest.mark.parametrize("between", ["and", "to", "or", "plus"])
def test_a_pair_of_amounts_comes_out_as_each_does_alone(between):
    """It was 10,200 for "one hundred and two hundred"."""
    from voiceio.numbers import _cardinal, _in_words
    rng = random.Random(7)
    for _ in range(1500):
        pair = []
        for _ in range(2):
            n, scale = rng.randint(10, 999), rng.choice(["", "", "thousand", "hundred"])
            if scale == "hundred":
                n = n % 90 + 10
            pair.append([*_in_words(n), *([scale] if scale else [])])
        if between == "and" and _cardinal([*pair[0], "and", *pair[1]]) is not None:
            continue            # "one hundred and twenty five" is one
        if any(w == "hundred" for w in pair[0][:-1]) and pair[0][-1] == "hundred":
            continue
        alone = [convert_numbers(" ".join(p)) for p in pair]
        assert convert_numbers(" ".join([*pair[0], between, *pair[1]])) == f" {between} ".join(alone), pair
