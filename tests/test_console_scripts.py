"""Every [project.scripts] entry must resolve: a renamed CLI function once left
`voiceio-toggle` dying with ImportError for two months."""
import importlib
import os
import socket
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from voiceio import cli, control

ROOT = Path(__file__).resolve().parent.parent


def _scripts() -> dict[str, str]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]


def test_every_console_script_resolves():
    for name, target in _scripts().items():
        module, _, attr = target.partition(":")
        assert callable(getattr(importlib.import_module(module), attr, None)), \
            f"{name} -> {target} does not resolve"


@pytest.fixture
def sent(monkeypatch):
    out: list[str] = []
    monkeypatch.setattr(control, "send", lambda command, path=None: out.append(command))
    return out


def test_voiceio_toggle_sends_toggle(monkeypatch, sent):
    monkeypatch.setattr("sys.argv", ["voiceio-toggle"])
    cli._cmd_toggle()
    assert sent == ["toggle"]


def test_voiceio_toggle_passes_its_arguments(monkeypatch, sent):
    monkeypatch.setattr("sys.argv", ["voiceio-toggle", "--release"])
    cli._cmd_toggle()
    assert sent == ["release"]


def test_voiceio_toggle_help_prints_usage_and_never_toggles(monkeypatch, sent, capsys):
    monkeypatch.setattr("sys.argv", ["voiceio-toggle", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        cli._cmd_toggle()
    assert exit_info.value.code == 0
    assert not sent
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("argv, command", control.ONE_WORD.items())
def test_the_short_path_and_the_full_cli_send_the_same(monkeypatch, sent, argv, command):
    monkeypatch.setattr("sys.argv", ["voiceio", *argv])
    cli._entry_point()
    cli.main()
    assert sent == [command, command]


def test_no_daemon_says_so_and_fails(monkeypatch, capsys):
    def nobody(command, path=None):
        raise FileNotFoundError
    monkeypatch.setattr(control, "send", nobody)
    monkeypatch.setattr("sys.argv", ["voiceio", "toggle"])
    with pytest.raises(SystemExit) as exit_info:
        cli._entry_point()
    assert exit_info.value.code == 1
    assert "not running" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="AF_UNIX")
def test_a_key_press_loads_no_heavy_module(tmp_path):
    """A shortcut starts this process on every press and recording waits for
    it: 60 ms of imports were three times what Python itself needs."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.bind(str(tmp_path / control.SOCKET_NAME))
        s.settimeout(10)
        # -S: an editable install's import hook loads some of these by itself.
        code = ("import sys; sys.argv[1:] = ['toggle']; from voiceio.cli import _entry_point; "
                "_entry_point(); print([m for m in ('argparse', 'logging', 'pathlib', 're', "
                "'dataclasses', 'subprocess', 'typing', 'voiceio.config') if m in sys.modules])")
        out = subprocess.run(
            [sys.executable, "-S", "-c", code], capture_output=True, text=True, check=True,
            env={**os.environ, "PYTHONPATH": str(ROOT), "XDG_RUNTIME_DIR": str(tmp_path)})
        assert s.recv(64) == b"toggle"
    assert out.stdout.strip() == "[]"
