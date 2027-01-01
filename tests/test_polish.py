"""The polish level: what each one changes, and that it applies live."""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voiceio import config, tray
from voiceio.commands import CommandProcessor
from voiceio.config import POLISH_LEVELS, Config, PolishConfig, load, set_value
from voiceio.core.engine import Engine
from voiceio.core.pipeline import Pipeline
from voiceio.corrections import CorrectionDict

SAID = "um i think twenty five people ,came to crisp jat new line period"


def _write(path, text):
    """Save the config the way an editor does, never within one mtime tick."""
    before = path.stat().st_mtime_ns if path.exists() else 0
    path.write_text(text)
    os.utime(path, ns=(before + 10**9, before + 10**9))


def _names(cfg, **kw):
    return [stage.name for stage in Pipeline.from_config(cfg, **kw).stages]


# ── what a level is ──────────────────────────────────────────────────────

def test_a_config_from_before_the_levels_keeps_its_pipeline(tmp_path):
    """No [polish] section: every old switch does what it did."""
    pc, llm, commands, corrections = MagicMock(), MagicMock(), MagicMock(), MagicMock()
    path = tmp_path / "config.toml"
    everything = ["disfluency", "cleanup", "numbers", "commands", "corrections", "postcorrect", "llm", "prefix"]
    for off, gone in [("", None), ("remove_disfluencies = false", "disfluency"),
                      ("punctuation_cleanup = false", "cleanup"), ("number_conversion = false", "numbers")]:
        path.write_text(f'[output]\nvoice_input_prefix = "[v]"\n{off}\n')
        cfg = load(path)
        assert cfg.polish.level == "tidy"
        assert _names(cfg, postcorrect=pc, llm=llm, commands=commands, corrections=corrections) == [
            n for n in everything if n != gone]


def test_raw_keeps_only_what_the_user_set_up(tmp_path):
    corrections = CorrectionDict(tmp_path / "corrections.json")
    corrections.add("crisp jat", "Crisp chat")
    llm = MagicMock()
    pipeline = Pipeline.from_config(Config(polish=PolishConfig("raw")), corrections=corrections,
                                    commands=CommandProcessor(), postcorrect=llm, llm=llm)
    text = pipeline(SAID, final=True).text
    assert text.startswith("um i think twenty five people, came to Crisp chat\n")
    assert not llm.mock_calls


def test_an_unknown_level_is_tidy(caplog):
    assert PolishConfig("shiny").level == "tidy"
    assert "shiny" in caplog.text


def _says(level, said, **out):
    cfg = Config(polish=PolishConfig(level))
    for key, value in out.items():
        setattr(cfg.output, key, value)
    return Pipeline.from_config(cfg)(said, final=True).text


def test_each_level_on_one_sentence():
    said = "um so we we should meet at three no wait make it twenty past four"
    assert _says("raw", said) == said
    assert _says("tidy", said) == "So we we should meet at three no wait make it 20 past four"
    assert _says("clean", "um we we should meet at three, no wait, ten") == "We should meet at 10"
    assert _says("polish", "um we we should meet at three, no wait, ten") == "We should meet at 10"


def test_clean_wins_over_the_old_filler_switch():
    assert _says("clean", "um we we should go", remove_disfluencies=False) == "We should go"
    assert _says("tidy", "um we should go", remove_disfluencies=False) == "Um we should go"


# ── the model stage ──────────────────────────────────────────────────────

SPOKEN = "So the invoice, basically the invoice has to go to Anna on Friday and it is not paid."


def _postcorrector(monkeypatch, answer, **settings):
    """A PostCorrector whose endpoint gives `answer`, and the prompts it got."""
    from voiceio import llm_api
    from voiceio.postcorrect import PostCorrector
    prompts = []

    def chat(_cfg, system, _user, **_kw):
        prompts.append(system)
        if isinstance(answer, Exception):
            raise answer
        return answer
    monkeypatch.setattr(llm_api, "chat", chat)
    cfg = Config()
    cfg.cloud.base_url = "http://localhost:1/v1"
    cfg.postcorrect = config.PostCorrectConfig(enabled=True, **settings)
    return PostCorrector(cfg), prompts


def _polished(editor, level, said=SPOKEN, final=True, **kw):
    cfg = Config(polish=PolishConfig(level))
    return Pipeline.from_config(cfg, postcorrect=editor, **kw)(said, final=final).text


@pytest.mark.parametrize("level,prompt", [("clean", "only DELETE and FIX"), ("polish", "well-written text")])
def test_the_model_gets_the_prompt_of_the_level(monkeypatch, level, prompt):
    better = "The invoice has to go to Anna on Friday and it is not paid."
    editor, prompts = _postcorrector(monkeypatch, better)
    assert _polished(editor, level) == better
    assert prompt in prompts[0]
    assert _polished(editor, level, final=False) == SPOKEN and len(prompts) == 1


def test_a_configured_prompt_is_the_polish_prompt_and_never_the_clean_one(monkeypatch):
    editor, prompts = _postcorrector(monkeypatch, None, prompt="Write like a pirate.")
    _polished(editor, "polish")
    _polished(editor, "clean")
    assert prompts[0] == "Write like a pirate." and "pirate" not in prompts[1]
    editor, prompts = _postcorrector(monkeypatch, None, mode="ramble")
    _polished(editor, "polish")
    assert prompts[0].startswith("You turn rambling")


@pytest.mark.parametrize("answer", [
    "The invoice has to go to Anna on Friday and it is paid.",       # lost the "not"
    "The invoice has to go to Maria on Friday and it is not paid.",
    "Sure! I sent the invoice to Anna on Friday, it is not paid.  " + "More text. " * 40,
    "I'm sorry, I can't help with that.",
    "", None, RuntimeError("connection refused"),
])
@pytest.mark.parametrize("level", ["clean", "polish"])
def test_an_unusable_answer_leaves_the_text_of_the_rules(monkeypatch, level, answer):
    editor, _ = _postcorrector(monkeypatch, answer)
    assert _polished(editor, level, "um " + SPOKEN) == SPOKEN


def test_only_one_model_runs(monkeypatch):
    """tidy runs both as configured, as before; a level needs one."""
    here, gone, other = MagicMock(), MagicMock(), MagicMock()
    here.is_available.return_value = other.is_available.return_value = True
    gone.is_available.return_value = False
    here.edit.side_effect = lambda text, **_: text
    _polished(here, "polish", llm=other)
    assert here.edit.called and not other.edit.called
    _polished(gone, "polish", llm=here)
    assert here.edit.call_count == 2 and not gone.edit.called
    assert here.edit.call_args.kwargs == {"level": "polish", "tone": "", "language": "en"}


# ── text that is already on screen ───────────────────────────────────────

def _session(typer, level, interims, final):
    """The typer's calls and the bubble's texts for a dictation."""
    from fakes import FakeDecoder
    from voiceio.streaming import StreamingSession
    recorder = MagicMock(sample_rate=16000)
    decoder = FakeDecoder()
    bubble = []
    s = StreamingSession(decoder, typer, recorder, on_interim=bubble.append, freeze_secs=0,
                         pipeline=Pipeline.from_config(Config(polish=PolishConfig(level))))
    for i, text in enumerate(interims, 1):
        s._process_and_display(text, np.zeros(16000 * i, dtype=np.float32), final=False)
    if final is None:
        s._commit_interim_on_final()
    else:
        s._process_and_display(final, np.zeros(16000 * 9, dtype=np.float32), final=True)
    return [(c[0], *c.args) for c in typer.method_calls if c[0] != "name"], bubble


INTERIMS = ["We should meet", "We should meet at three.", "We should meet at three. Sorry, four."]


def test_a_keystroke_typer_types_once_when_the_level_rewrites():
    from voiceio.typers.base import TyperBackend
    typed, bubble = _session(MagicMock(spec=TyperBackend), "clean", INTERIMS, INTERIMS[-1])
    assert typed == [("type_text", "We should meet at four.")]
    assert bubble == ["We should meet", "We should meet at three.", "We should meet at four."]
    typed, _ = _session(MagicMock(spec=TyperBackend), "tidy", INTERIMS, INTERIMS[-1])
    assert typed[0] == ("type_text", "We should")     # while speaking, less the last word


def test_without_type_live_a_keystroke_typer_types_only_the_final_text():
    """output.type_live = false: the words show in the bubble alone, also
    after the app's style becomes known."""
    from voiceio.streaming import StreamingSession
    from voiceio.typers.base import TyperBackend
    typer, bubble = MagicMock(spec=TyperBackend), []
    tidy = Pipeline.from_config(Config(polish=PolishConfig("tidy")))
    s = StreamingSession(MagicMock(), typer, MagicMock(sample_rate=16000), type_live=False,
                         on_interim=bubble.append, freeze_secs=0, pipeline=tidy)
    s._process_and_display("We should meet", np.zeros(16000, np.float32), final=False)
    s.set_pipeline(tidy)
    s._process_and_display("We should meet at three.", np.zeros(32000, np.float32), final=False)
    typer.type_text.assert_not_called()
    assert bubble == ["We should meet", "We should meet at three."]
    s._process_and_display("We should meet at four.", np.zeros(48000, np.float32), final=True)
    typer.type_text.assert_called_once_with("We should meet at four.")
    typer.delete_chars.assert_not_called()


def test_type_live_reaches_the_session_from_the_config():
    from voiceio.core.engine import Engine
    from voiceio.config import OutputConfig
    engine = MagicMock(cfg=Config(output=OutputConfig(type_live=False)))
    session = Engine.session(engine, MagicMock(sample_rate=16000), MagicMock())
    assert session._hold is True


def test_what_was_held_back_is_typed_when_the_final_decode_fails():
    from voiceio.typers.base import TyperBackend
    typed, _ = _session(MagicMock(spec=TyperBackend), "clean", INTERIMS, None)
    assert typed == [("type_text", "We should meet at four.")]


@pytest.mark.parametrize("change", ["pipeline", "typer"])
def test_what_was_held_back_survives_a_change_of_style_or_typer(change):
    """The app's style is often known only after the first words."""
    from voiceio.core.decoders.base import DecodeError
    from voiceio.streaming import StreamingSession
    from voiceio.typers.base import StreamingTyper, TyperBackend
    typer = MagicMock(spec=TyperBackend if change == "pipeline" else StreamingTyper)
    decoder = MagicMock()
    s = StreamingSession(decoder, typer, MagicMock(sample_rate=16000), pipeline=Pipeline.from_config(Config(polish=PolishConfig("clean"))))
    s._process_and_display("Hello there.", np.zeros(16000), final=False)
    if change == "pipeline":
        s.set_pipeline(Pipeline.from_config(Config()))
    else:       # from the IBus preview, which is gone, to a typer that presses keys
        typer = MagicMock(spec=TyperBackend)
        s.set_typer(typer)
    decoder.decode.side_effect = DecodeError("timed out")
    assert s.stop(np.ones(16000 * 2, np.float32)) == "Hello there."
    typer.type_text.assert_called_once_with("Hello there.")


def test_scratch_that_drops_everything_when_command_editing_is_on():
    cfg = Config(polish=PolishConfig("clean"))
    said = "Book it for Monday, scratch that, Tuesday."
    editing = Pipeline.from_config(cfg, commands=CommandProcessor(editing=True))
    assert editing(said, final=True).abort
    assert Pipeline.from_config(cfg, commands=CommandProcessor())(said, final=True).text == "Book it for Tuesday."


def test_an_ibus_preview_shows_what_will_be_committed():
    from voiceio.typers.base import StreamingTyper
    typed, _ = _session(MagicMock(spec=StreamingTyper), "clean", INTERIMS, INTERIMS[-1])
    assert typed == [("update_preedit", "We should meet"), ("update_preedit", "We should meet at three."),
                     ("update_preedit", "We should meet at four."), ("commit_text", "We should meet at four.")]


# ── it applies to the next dictation ─────────────────────────────────────

def test_the_next_dictation_uses_the_new_level(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("")
    decoder = MagicMock()
    engine = Engine.from_config(load(path), decoder=decoder)
    engine.bias()
    under_way = engine.pipeline
    assert under_way("um twenty five").text == "25"
    _write(path, '[polish]\nlevel = "raw"\n')
    engine.bias()
    assert engine.pipeline("um twenty five").text == "um twenty five"
    assert under_way("um twenty five").text == "25"     # a session under way keeps its own
    same = engine.pipeline
    engine.bias()
    assert engine.pipeline is same


def test_a_half_saved_file_changes_nothing(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[polish]\nlevel = "raw"\n')
    cfg = load(path)
    _write(path, '[polish]\nlevel = "ti')
    assert config.refresh_polish(cfg) is False and cfg.polish.level == "raw"
    path.unlink()
    assert config.refresh_polish(cfg) is False and cfg.polish.level == "raw"


def test_a_config_without_a_file_is_never_reloaded():
    assert config.refresh_polish(Config()) is False


# ── the command ──────────────────────────────────────────────────────────

@pytest.fixture
def config_path(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('# mine\n[output]\nstreaming = false\n')
    monkeypatch.setattr(config, "CONFIG_PATH", path)
    return path


def _polish(level=None):
    from voiceio.cli.polish import cmd_polish
    cmd_polish(argparse.Namespace(level=level))


def test_command_sets_and_shows(config_path, capsys, monkeypatch):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    _polish("raw")
    assert "* raw" in capsys.readouterr().out
    assert config_path.read_text().startswith("# mine\n[output]\nstreaming = false\n")
    assert load().polish.level == "raw"
    before = config_path.read_text()
    _polish()
    assert "* raw" in capsys.readouterr().out and config_path.read_text() == before


def test_steps(config_path):
    levels = list(POLISH_LEVELS)
    with patch("voiceio.feedback.notify") as notify:
        _polish(levels[0])
        _polish("down")
        assert load().polish.level == levels[0]
        for expected in levels[1:]:
            _polish("up")
            assert load().polish.level == expected
        _polish("up")
        assert load().polish.level == levels[-1]
        _polish("next")
        assert load().polish.level == levels[0]
    assert notify.call_args.args[0] == f"Polish: {levels[0]}"   # no terminal: say it


# ── the tray menu ────────────────────────────────────────────────────────

def test_choosing_in_the_tray_writes_the_config(config_path, monkeypatch):
    monkeypatch.setattr(tray, "_polish", "tidy")
    monkeypatch.setattr(tray, "_on_polish", lambda level: set_value("polish", "level", level))
    proc = MagicMock(stdout=io.BytesIO(b"polish:raw\npolish:nonsense\n"))
    proc.poll.return_value = None
    tray._read_stdout(proc, lambda: None)
    assert load().polish.level == "raw"


def test_the_tray_follows_a_change_made_elsewhere(monkeypatch):
    monkeypatch.setattr(tray, "_polish", "tidy")
    monkeypatch.setattr(tray, "_backend", "indicator")
    chosen = []
    monkeypatch.setattr(tray, "_on_polish", chosen.append)
    with patch.object(tray, "_send") as send:
        tray.set_polish("tidy")
        send.assert_not_called()
        tray.set_polish("raw")
        send.assert_called_once_with("polish raw")
    tray._choose_polish("raw")      # GTK reports the item we just switched on
    assert chosen == []


def test_the_indicator_is_told_the_levels(tmp_path, monkeypatch):
    monkeypatch.setattr(tray, "_polish", "raw")
    with patch.object(subprocess, "Popen") as popen:
        tray._start_indicator(tmp_path, ["a"] * 90, 100, "python3")
    argv = popen.call_args.args[0]
    assert argv[argv.index("--polish") + 1] == "raw"
    assert argv[argv.index("--polish-levels") + 1] == ",".join(POLISH_LEVELS)
