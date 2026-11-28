"""Tests for `voiceio upgrade` install-method detection and CLI."""
from __future__ import annotations

import argparse

from voiceio.cli import upgrade


def test_detect_install_identifies_pipx_uv_deb_source_and_pip(tmp_path):
    m = upgrade.detect_install(prefix="/home/u/.local/share/pipx/venvs/python-voiceio")
    assert m.kind == "pipx" and m.command == ("pipx", "upgrade", "python-voiceio")

    m = upgrade.detect_install(prefix="/home/u/.local/share/uv/tools/python-voiceio")
    assert m.kind == "uv-tool" and m.command == ("uv", "tool", "upgrade", "python-voiceio")

    m = upgrade.detect_install(prefix="/opt/voiceio/venv")
    assert m.kind == "deb" and m.command is None and "sudo apt install ./voiceio_*.deb" in m.instructions

    repo = tmp_path / "voiceio"
    (repo / ".git").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname='python-voiceio'\n")
    pkg = repo / "voiceio" / "cli" / "upgrade.py"
    pkg.parent.mkdir(parents=True)
    pkg.write_text("")
    m = upgrade.detect_install(prefix=repo / ".venv", pkg_file=pkg)
    assert m.kind == "source" and m.command is None and "git -C" in m.instructions

    plain = tmp_path / "venv"
    plain_pkg = plain / "lib" / "python3.12" / "site-packages" / "voiceio" / "cli" / "upgrade.py"
    plain_pkg.parent.mkdir(parents=True)
    plain_pkg.write_text("")
    m = upgrade.detect_install(prefix=plain, pkg_file=plain_pkg)
    assert m.kind == "pip" and m.command is not None and "pip" in m.command


def test_cmd_upgrade_prints_instructions_without_running(monkeypatch, capsys):
    monkeypatch.setattr("voiceio.install_env.running_ephemeral", lambda: False)
    monkeypatch.setattr(upgrade, "detect_install", lambda: upgrade.InstallMethod(
        "pipx", ("pipx", "upgrade", "python-voiceio"), "pipx upgrade python-voiceio"))
    upgrade.cmd_upgrade(argparse.Namespace(run=False))
    out = capsys.readouterr().out
    assert "pipx upgrade python-voiceio" in out
    assert "voiceio upgrade --run" in out
