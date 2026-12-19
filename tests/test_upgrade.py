"""Tests for `voiceio upgrade` install-method detection and CLI."""
from __future__ import annotations

import argparse

import pytest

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


def test_update_status_compares_numerically_and_never_claims_a_prerelease_is_old():
    assert upgrade.update_status("1.24.9", "1.24.10") == "voiceio 1.24.10 is available (you have 1.24.9)."
    assert upgrade.update_status("1.24.10", "1.24.9") == "voiceio 1.24.10 is up to date."
    assert upgrade.update_status("1.24.9", "1.24.9") == "voiceio 1.24.9 is up to date."
    assert upgrade.update_status("1.25.0.dev1", "1.24.9") == "voiceio 1.25.0.dev1 is up to date."
    assert "Could not reach PyPI" in upgrade.update_status("1.24.9", None)


@pytest.mark.parametrize("older, newer", [
    ("1.25.0", "1.25.0.post1"),
    ("1.25.0rc1", "1.25.0"),
    ("1.25.0.dev1", "1.25.0a1"),
    ("1.25.0a1.dev1", "1.25.0a1"),
    ("1.25.0a2", "1.25.0b1"),
    ("1.25.0", "1.25.1.dev1"),
    ("1.24.9", "1.24.10"),
    ("1.25.0.post1", "1.25.1"),
    ("1.25.0", "1!1.0"),
    ("1!1.0", "1!1.0.1"),
    ("v1.25.0", "1!0.1"),
])
def test_version_order_follows_pep440(older, newer):
    """review: 1.25.0.post1 was 'up to date', 1.25.0.0 'newer' than 1.25.0."""
    assert upgrade._version_key(older) < upgrade._version_key(newer)


def test_equal_versions_and_invalid_ones():
    assert upgrade._version_key("1.25.0") == upgrade._version_key("1.25.0.0")
    assert upgrade._version_key("1.25.0+local.1") == upgrade._version_key("1.25.0")
    assert upgrade.update_status("1.25.0", "1.25.0.0") == "voiceio 1.25.0 is up to date."
    assert upgrade.update_status("1.25.0", "1.25.0.post1").startswith("voiceio 1.25.0.post1 is available")
    assert upgrade._version_key("banana") is None
    assert "Could not compare" in upgrade.update_status("1.25.0", "banana")


def test_latest_version_reads_pypi_and_returns_none_offline(monkeypatch):
    import io
    import json
    import urllib.request

    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["ua"] = req.full_url, req.get_header("User-agent")
        return io.BytesIO(json.dumps({"info": {"version": "9.9.9"}}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert upgrade.latest_version() == "9.9.9"
    assert seen["url"] == "https://pypi.org/pypi/python-voiceio/json"
    assert seen["ua"].startswith("voiceio/")

    def offline(req, timeout):
        raise OSError("no network")

    monkeypatch.setattr(urllib.request, "urlopen", offline)
    assert upgrade.latest_version() is None


def test_upgrade_check_prints_the_upgrade_command_only_when_newer(monkeypatch, capsys):
    monkeypatch.setattr(upgrade, "latest_version", lambda timeout=5.0: "999.0.0")
    monkeypatch.setattr("voiceio.install_env.running_ephemeral", lambda: False)
    upgrade.cmd_upgrade(argparse.Namespace(run=False, check=True))
    out = capsys.readouterr().out
    assert "999.0.0 is available" in out and "To upgrade:" in out

    monkeypatch.setattr(upgrade, "latest_version", lambda timeout=5.0: "0.0.1")
    upgrade.cmd_upgrade(argparse.Namespace(run=False, check=True))
    out = capsys.readouterr().out
    assert "is up to date" in out and "To upgrade:" not in out


def test_doctor_update_check_is_off_unless_the_flag_is_given():
    from voiceio.cli import doctor
    parser = argparse.ArgumentParser()
    doctor.register(parser.add_subparsers())
    assert parser.parse_args(["doctor"]).check_update is False
    assert parser.parse_args(["doctor", "--check-update"]).check_update is True


def test_epoch_ranks_first():
    assert upgrade.update_status("1.25.0", "1!1.0").startswith("voiceio 1!1.0 is available")
    assert upgrade.update_status("1!1.0", "1.25.0") == "voiceio 1!1.0 is up to date."


def _run_upgrade(monkeypatch, kind, after, current="1.24.8"):
    monkeypatch.setattr("voiceio.install_env.running_ephemeral", lambda: False)
    monkeypatch.setattr("voiceio.__version__", current)
    cmd = ("uv", "tool", "upgrade", "python-voiceio")
    monkeypatch.setattr(upgrade, "detect_install",
                        lambda: upgrade.InstallMethod(kind, cmd, " ".join(cmd)))
    ran = []
    monkeypatch.setattr(upgrade.subprocess, "run",
                        lambda c, **kw: ran.append(c) or argparse.Namespace(returncode=0))
    monkeypatch.setattr(upgrade, "installed_version", lambda: after)
    upgrade.cmd_upgrade(argparse.Namespace(run=True))
    assert ran == [list(cmd)]


def test_upgrade_run_that_changes_nothing_says_so_and_explains_a_uv_pin(monkeypatch, capsys):
    _run_upgrade(monkeypatch, "uv-tool", "1.24.8")
    out = capsys.readouterr().out
    assert "Upgraded" not in out and "Upgrade complete" not in out
    assert "still 1.24.8" in out and upgrade.UV_UNPIN in out


def test_upgrade_run_reports_the_new_version(monkeypatch, capsys):
    _run_upgrade(monkeypatch, "pipx", "1.25.1")
    out = capsys.readouterr().out
    assert "Upgraded voiceio 1.24.8 -> 1.25.1" in out and "uv keeps" not in out


def test_upgrade_run_with_an_unreadable_version_claims_nothing(monkeypatch, capsys):
    _run_upgrade(monkeypatch, "pip", None)
    out = capsys.readouterr().out
    assert "Upgraded" not in out and "voiceio --version" in out


def test_installed_version_reads_this_environment():
    from importlib.metadata import PackageNotFoundError, version
    try:
        expected = version("python-voiceio")
    except PackageNotFoundError:
        expected = None
    assert upgrade.installed_version() == expected


def test_installed_version_ignores_metadata_in_the_working_directory(tmp_path, monkeypatch):
    """review: a checkout's egg-info in the cwd shadowed the installed version."""
    from importlib.metadata import PackageNotFoundError, version
    try:
        expected = version("python-voiceio")
    except PackageNotFoundError:
        expected = None
    egg = tmp_path / "python_voiceio.egg-info"
    egg.mkdir()
    (egg / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: python-voiceio\nVersion: 99.0.0\n")
    monkeypatch.chdir(tmp_path)
    import subprocess
    import sys
    shadowed = subprocess.run(
        [sys.executable, "-c",
         "from importlib.metadata import version; print(version('python-voiceio'))"],
        capture_output=True, text=True).stdout.strip()
    assert shadowed == "99.0.0"   # the trap is real without -P
    assert upgrade.installed_version() == expected != "99.0.0"
