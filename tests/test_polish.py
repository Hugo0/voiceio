"""The polish level: what each one changes, and that it applies live."""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
from unittest.mock import MagicMock, patch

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
