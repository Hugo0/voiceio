"""Tests for number word to digit conversion."""
from __future__ import annotations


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
        assert convert_numbers("one two point five") == "one 2.5"   # two numbers

    def test_with_a_unit(self):
        assert convert_numbers("up two point five percent.") == "up 2.5%."
        assert convert_numbers("two point five million users") == "2.5 million users"
        assert convert_numbers("a ten point five inch screen") == "a 10.5 inch screen"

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
