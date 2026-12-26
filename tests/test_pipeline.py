"""Tests for the composable text pipeline."""
from __future__ import annotations

from unittest.mock import MagicMock

from voiceio.commands import CommandProcessor
from voiceio.config import Config
from voiceio.core.pipeline import (
    Commands, Pipeline, Prefix, StageContext, StageResult,
)


class Upper:
    name = "upper"
    final_only = True

    def __call__(self, text, ctx):
        return StageResult(text.upper())


def test_final_only_stages_skip_interim_passes():
    pipe = Pipeline([Upper()])
    assert pipe("hi", final=False).text == "hi"
    assert pipe("hi", final=True).text == "HI"


def test_timings_recorded_per_stage():
    result = Pipeline([Upper(), Prefix("[v]")])("hi", final=True)
    assert set(result.timings) == {"upper", "prefix"}
    assert result.text == "[v] HI"


def test_scratch_that_aborts_and_stops_later_stages():
    later = MagicMock()
    later.final_only = False
    pipe = Pipeline([Commands(CommandProcessor(editing=True)), later])
    result = pipe("hello world scratch that", final=False)
    assert result.abort and result.text == ""
    later.assert_not_called()


def test_no_dictated_word_reaches_the_log(tmp_path, caplog):
    from voiceio.corrections import CorrectionDict
    caplog.set_level("DEBUG")
    words = CorrectionDict(tmp_path / "corrections.json")
    words.flag_word("Zanzibar")
    words.add("Zanzibar", "Timbuktu")
    words.remove("Zanzibar")
    assert words.list_flagged() == ["Zanzibar"]
    assert "Zanzibar" not in caplog.text and "Timbuktu" not in caplog.text


def test_correct_that_flags_only_on_final_pass():
    """Regression: the flag was written to disk on every interim pass."""
    flagged = []
    pipe = Pipeline([Commands(CommandProcessor(editing=True))], on_flag=flagged.append)
    assert pipe("hello world correct that", final=False).abort
    assert flagged == []
    assert pipe("hello world correct that", final=True).abort
    assert flagged == ["world"]


def test_from_config_builds_stack_in_order():
    cfg = Config()
    cfg.output.remove_disfluencies = True
    cfg.output.punctuation_cleanup = True
    cfg.output.number_conversion = True
    cfg.output.voice_input_prefix = "[voice]"
    corrections = MagicMock()
    pipe = Pipeline.from_config(cfg, corrections=corrections,
                                commands=CommandProcessor())
    assert [s.name for s in pipe.stages] == [
        "disfluency", "cleanup", "numbers", "commands", "corrections", "prefix"]


def test_prefix_strip_roundtrip():
    p = Prefix("[voice]")
    assert p.strip(p("hello", StageContext(final=True)).text) == "hello"


def test_a_dictation_of_only_fillers_types_nothing_not_the_prefix():
    cfg = Config()
    cfg.output.remove_disfluencies = True
    cfg.output.voice_input_prefix = "[voice]"
    pipe = Pipeline.from_config(cfg, commands=CommandProcessor())
    for text in ("Mm-hmm.", "Mm-hmm. Mm-hmm.", "Um. Uh. Mm-hmm!"):
        assert pipe(text, final=True).text == "", text


def test_near_misses_of_listed_terms_are_spelled_after_corrections(tmp_path):
    from voiceio.config import ModelConfig
    from voiceio.corrections import CorrectionDict
    from voiceio.vocabulary import VocabularyLoader
    listed = tmp_path / "vocabulary.txt"
    listed.write_text("Quillhaven\n")
    corrections = CorrectionDict(tmp_path / "corrections.json")
    corrections.add("Quilhavn", "Quilhaven")    # another place: the user's rule wins
    cfg = Config()
    loader = VocabularyLoader(ModelConfig(vocabulary_file=str(listed)))
    pipe = Pipeline.from_config(cfg, corrections=corrections, vocabulary=loader)
    assert pipe("Ask Quillhavn or Quilhavn.").text == "Ask Quillhaven or Quilhaven."
    cfg.output.vocabulary_spelling = False
    pipe = Pipeline.from_config(cfg, corrections=corrections, vocabulary=loader)
    assert pipe("Ask Quillhavn.").text == "Ask Quillhavn."
