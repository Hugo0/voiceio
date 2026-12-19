"""Tests for `voiceio upgrade` install-method detection and CLI."""
from __future__ import annotations

import argparse

from voiceio.cli import upgrade


def test_detect_install_identifies_pipx_uv_deb_rpm_aur_nix_source_and_pip(tmp_path):
    empty_pacman = tmp_path / "no-pacman"
    m = upgrade.detect_install(prefix="/nix/store/abc123-python-voiceio")
    assert m.kind == "nix" and m.command is None and "nix flake update" in m.instructions

    m = upgrade.detect_install(prefix="/home/u/.local/share/pipx/venvs/python-voiceio")
    assert m.kind == "pipx" and m.command == ("pipx", "upgrade", "python-voiceio")

    m = upgrade.detect_install(prefix="/home/u/.local/share/uv/tools/python-voiceio")
    assert m.kind == "uv-tool" and m.command == ("uv", "tool", "upgrade", "python-voiceio")

    m = upgrade.detect_install(prefix="/opt/voiceio/venv", pacman_root=empty_pacman)
    assert m.kind == "deb" and m.command is None and "sudo apt install ./voiceio_*.deb" in m.instructions

    # The .rpm's bundle carries a marker; the path alone can't tell it from a .deb.
    rpm_prefix = tmp_path / "usr-lib-voiceio"
    rpm_prefix.mkdir()
    (rpm_prefix / "voiceio-packaged").write_text("rpm\n")
    m = upgrade.detect_install(prefix=rpm_prefix, pacman_root=empty_pacman)
    assert m.kind == "rpm" and m.command is None
    assert "sudo dnf install ./voiceio-*.x86_64.rpm" in m.instructions

    pacman = tmp_path / "pacman"
    (pacman / "voiceio-1.18.20-1").mkdir(parents=True)
    m = upgrade.detect_install(prefix="/usr/lib/voiceio/venv", pacman_root=pacman)
    assert m.kind == "aur" and m.command is None and "AUR" in m.instructions

    repo = tmp_path / "voiceio"
    (repo / ".git").mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "python-voiceio"\n')
    pkg = repo / "voiceio" / "cli" / "upgrade.py"
    pkg.parent.mkdir(parents=True)
    pkg.write_text("")
    m = upgrade.detect_install(prefix=repo / ".venv", pkg_file=pkg)
    assert m.kind == "source" and m.command is None and "git -C" in m.instructions

    # An unrelated project's venv must NOT be misdetected as a voiceio source checkout.
    other = tmp_path / "other-project"
    (other / ".git").mkdir(parents=True)
    (other / "pyproject.toml").write_text('[project]\nname = "my-other-app"\n')
    other_pkg = other / ".venv" / "lib" / "python3.12" / "site-packages" / "voiceio" / "cli" / "upgrade.py"
    other_pkg.parent.mkdir(parents=True)
    other_pkg.write_text("")
    m = upgrade.detect_install(prefix=other / ".venv", pkg_file=other_pkg)
    assert m.kind == "pip" and m.command is not None and "pip" in m.command


def test_cmd_upgrade_prints_instructions_without_running(monkeypatch, capsys):
    monkeypatch.setattr("voiceio.install_env.running_ephemeral", lambda: False)
    monkeypatch.setattr(upgrade, "detect_install", lambda: upgrade.InstallMethod(
        "pipx", ("pipx", "upgrade", "python-voiceio"), "pipx upgrade python-voiceio"))
    upgrade.cmd_upgrade(argparse.Namespace(run=False))
    out = capsys.readouterr().out
    assert "pipx upgrade python-voiceio" in out
    assert "voiceio upgrade --run" in out
