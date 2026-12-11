"""Every [project.scripts] entry must resolve: a renamed CLI function once left
`voiceio-toggle` dying with ImportError for two months."""
import importlib
import tomllib
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent


def _scripts() -> dict[str, str]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]


def test_every_console_script_resolves():
    for name, target in _scripts().items():
        module, _, attr = target.partition(":")
        assert callable(getattr(importlib.import_module(module), attr, None)), \
            f"{name} -> {target} does not resolve"


def test_voiceio_toggle_sends_toggle(monkeypatch):
    from voiceio import cli
    monkeypatch.setattr("sys.argv", ["voiceio-toggle"])
    with patch("voiceio.hotkeys.socket_backend.send_command", return_value=True) as send:
        cli._cmd_toggle()
    send.assert_called_once_with("toggle")


def test_voiceio_toggle_passes_its_arguments(monkeypatch):
    from voiceio import cli
    monkeypatch.setattr("sys.argv", ["voiceio-toggle", "--release"])
    with patch("voiceio.hotkeys.socket_backend.send_command", return_value=True) as send:
        cli._cmd_toggle()
    send.assert_called_once_with("release")


def test_voiceio_toggle_help_prints_usage_and_never_toggles(monkeypatch, capsys):
    import pytest
    from voiceio import cli
    monkeypatch.setattr("sys.argv", ["voiceio-toggle", "--help"])
    with patch("voiceio.hotkeys.socket_backend.send_command") as send, \
            pytest.raises(SystemExit) as exit_info:
        cli._cmd_toggle()
    assert exit_info.value.code == 0
    send.assert_not_called()
    assert "usage:" in capsys.readouterr().out
