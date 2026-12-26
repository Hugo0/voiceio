"""What the guides promise, made true in the code (reading 5 of 26 December 2026)."""
from __future__ import annotations

import subprocess
import sys

import pytest

from voiceio import cli, config
from voiceio.core.decoders.whispercpp import WhisperCppServer
from voiceio.prompt import PromptBuilder


def _run(monkeypatch, capsys, *argv):
    monkeypatch.setattr(sys, "argv", ["voiceio", *argv])
    cli.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("url, remote", [
    ("http://127.0.0.1:8080", False), ("http://localhost:8080", False), ("http://[::1]:8080", False),
    ("http://127.0.0.9:8080", False), ("http://127.example.com:8080", True),
    ("http://10.0.0.4:8080", True), ("https://gpu.example.org", True),
])
def test_raw_words_do_not_go_to_another_computer_later(url, remote):
    from types import SimpleNamespace

    from voiceio.core.bias import BiasProvider
    prompts = PromptBuilder("")
    prompts.add_transcript("A secret sentence.", private=True)
    prompts.add_transcript("An open sentence.")
    provider = BiasProvider(SimpleNamespace(usage=False), prompts=prompts)
    prompt = provider.bias_for(WhisperCppServer(url).capabilities).prompt
    assert "An open sentence." in prompt and ("secret" in prompt) is not remote


def test_only_private_words_leave_no_prompt():
    prompts = PromptBuilder("")
    prompts.add_transcript("A secret sentence.", private=True)
    assert prompts.build(private=False) is None and prompts.build() == "A secret sentence."


def test_keep_no_more_recordings_means_now(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("[data]\nretain_audio = true\n")
    cfg = config.load(path)
    path.write_text("[data]\nretain_audio = false\n[history]\nenabled = false\n")
    cfg.stamp = 0
    assert config.refresh_polish(cfg)
    assert cfg.data.retain_audio is False and cfg.history.enabled is False


def test_keeping_more_waits_for_a_restart(tmp_path):
    """Else a dictation still being finished is kept, though it was spoken when
    nothing was to be kept."""
    path = tmp_path / "config.toml"
    path.write_text("[history]\nenabled = false\n")
    cfg = config.load(path)
    path.write_text("[data]\nretain_audio = true\ncapture_context = true\nmax_audio_mb = 9\n")
    cfg.stamp = 0
    assert config.refresh_polish(cfg)
    assert not (cfg.data.retain_audio or cfg.data.capture_context or cfg.history.enabled)
    assert cfg.data.max_audio_mb == 9 and config.load(path).data.retain_audio


@pytest.mark.parametrize("key, value, says", [
    ("data.retain_audio", "true", "service restart"), ("history.enabled", "true", "service restart"),
    ("style.enabled", "true", "from the next dictation"),
    ("data.retain_audio", "false", "from the next dictation"), ("polish.level", "clean", "from the next dictation"),
    ("output.continue_sentence", "true", "service restart"), ("learn.min_new", "40", ""),
])
def test_config_set_says_when_it_applies(monkeypatch, capsys, key, value, says):
    out = _run(monkeypatch, capsys, "config", "set", key, value)
    assert says in out and (says or "Applies" not in out)


def test_an_automatic_model_fits_the_language_of_the_command_line(monkeypatch):
    monkeypatch.setattr("voiceio.core.decoders.catalog.default_model", lambda language="en": f"for {language}")
    model = config.ModelConfig()
    model.choose(language="es")
    assert (model.name, model.language) == ("for es", "es")
    model.choose("small", "fr")
    assert (model.name, model.language) == ("small", "fr")
    model.choose(language="de")
    assert model.name == "small"
    model.choose("auto")
    assert model.name == "for de"


def test_history_search_takes_a_limit(monkeypatch, capsys):
    from voiceio import history
    for i in range(25):
        history.append(f"apple {i}")
    assert "25 shown" in _run(monkeypatch, capsys, "history", "-s", "apple")
    out = _run(monkeypatch, capsys, "history", "-s", "apple", "-n", "2")
    assert "2 shown" in out and "apple 24" in out and "apple 22" not in out
    assert "20 shown" in _run(monkeypatch, capsys, "history")
    assert "25 shown" in _run(monkeypatch, capsys, "history", "-n", "0")


def test_style_on_can_look_at_another_app(monkeypatch, capsys):
    monkeypatch.setattr("voiceio.focus.focused_app", lambda: None)
    assert "Why:" in _run(monkeypatch, capsys, "style", "on", "--in", "0.01")
    assert "Why:" not in _run(monkeypatch, capsys, "style", "on")


@pytest.mark.parametrize("listed, left", [
    ("['{p}']", "[]"), ("['/other/', '{p}']", "['/other/']"), ("['/other/']", None), ("@as []", None),
])
def test_uninstall_takes_the_gnome_shortcut_back(monkeypatch, listed, left):
    from voiceio.setup import hotkey
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=listed.format(p=hotkey._GNOME_PATH) + "\n")
    monkeypatch.setattr(hotkey.subprocess, "run", run)
    assert hotkey.remove_gnome_shortcut() is (left is not None)
    written = [c[-1] for c in calls if c[1] == "set"]
    assert written == ([left] if left is not None else [])
