"""A model that doesn't know the user's language: never offered, never silent."""
import types

import pytest

from voiceio import config
from voiceio.core.decoders.catalog import (
    CATALOG, COHERE_NANO, PARAKEET, PARAKEET_ULTRA, default_model, language_problem, understands,
)


@pytest.mark.parametrize("name,language,yes", [
    (PARAKEET, "en", True), (PARAKEET, "de", False), (PARAKEET, "auto", False),
    (PARAKEET_ULTRA, "sv", True), (PARAKEET_ULTRA, "ja", False), (PARAKEET_ULTRA, "auto", True),
    (COHERE_NANO, "ja", True), (COHERE_NANO, "sv", False),
    ("distil-large-v3", "en", True), ("distil-large-v3", "fr", False),
    ("small", "tr", True), ("small.en", "tr", False), ("small", "auto", True),
    ("/home/me/models/mine", "de", True), ("sherpa:/home/me/run/sherpa", "de", True),
    ("whispercpp:http://127.0.0.1:9", "de", True), (PARAKEET, "", True),
])
def test_what_each_model_understands(name, language, yes):
    assert understands(name, language) is yes
    assert bool(language_problem(name, language)) is not yes


def test_the_default_model_always_fits():
    from voiceio.setup.languages import WHISPER_LANGUAGES
    for language in [*WHISPER_LANGUAGES, "auto"]:
        assert understands(default_model(language), language), language


def test_setup_offers_only_models_that_fit():
    from voiceio.setup.speech import model_choices
    names = {m.name for m in CATALOG}
    for language in ("en", "de", "ja", "sv", "tr", "auto"):
        offered = [c[0] for c in model_choices(language)]
        assert offered and all(understands(n, language) for n in offered), language
        assert "small" in offered and names.issuperset(set(offered) - {"tiny", "base"})


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / "config.toml"
    path.write_text('[model]\nname = "small"\nlanguage = "de"\n', encoding="utf-8")
    monkeypatch.setattr(config, "CONFIG_PATH", path)
    return path


def test_switching_to_a_model_that_does_not_fit_says_so(home, capsys):
    from voiceio.cli import models
    models.cmd_use(types.SimpleNamespace(name="distil-large-v3"))
    out = capsys.readouterr().out
    assert "German" in out and "only English" in out and "voiceio models use auto" in out
    models.cmd_use(types.SimpleNamespace(name="large-v3-turbo"))
    assert "German" not in capsys.readouterr().out


def test_changing_the_language_says_so_too(home, capsys):
    from voiceio.cli import configcmd
    home.write_text(f'[model]\nname = "{PARAKEET}"\nlanguage = "en"\n', encoding="utf-8")
    configcmd.cmd_set(types.SimpleNamespace(key="model.beam_size", value="2"))
    configcmd.cmd_set(types.SimpleNamespace(key="model.language", value="en"))
    assert "note:" not in capsys.readouterr().out
    configcmd.cmd_set(types.SimpleNamespace(key="model.language", value="pl"))
    assert "Polish" in capsys.readouterr().out


def test_doctor_says_so_and_the_public_report_does_not_name_the_language(home):
    from voiceio import health
    assert health._language_problem() == ""
    home.write_text(f'[model]\nname = "{PARAKEET}"\nlanguage = "de"\n', encoding="utf-8")
    why = health._language_problem()
    assert "German" in why
    report = health.check_health()
    assert why in report.warnings and "German" not in report.public_wording[why]
