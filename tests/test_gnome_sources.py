"""GNOME's list of input sources: read, and voiceio added to it."""
from __future__ import annotations

import subprocess
from unittest.mock import MagicMock

import pytest

from voiceio import health
from voiceio.ibus import install

GET = ["gsettings", "get", "org.gnome.desktop.input-sources", "sources"]


@pytest.fixture
def gnome(monkeypatch):
    """A GNOME whose gsettings answers with `state["sources"]` and takes only
    a list that parses, as the real one does."""
    state = {"sources": "[('xkb', 'us')]", "layout": "de", "is_gnome": True}

    def run(cmd, **kw):
        if cmd == GET:
            return subprocess.CompletedProcess(cmd, 0, state["sources"] + "\n", "")
        assert cmd[:2] == ["gsettings", "set"], cmd
        try:
            compile(cmd[4], "value", "eval")
        except SyntaxError:
            return subprocess.CompletedProcess(cmd, 1, "", "expected value")
        state["sources"] = cmd[4]
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(install.subprocess, "run", run)
    monkeypatch.setattr(install.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr("voiceio.typers.keymap.system_layout", lambda: state["layout"])
    monkeypatch.setattr("voiceio.platform.detect", lambda: MagicMock(is_gnome=state["is_gnome"]))
    return state


@pytest.mark.parametrize("before, layout, after", [
    ("[('xkb', 'us')]", "de", "[('xkb', 'us'), ('ibus', 'voiceio')]"),
    ("[('xkb', 'us'), ('ibus', 'voiceio')]", "de", "[('xkb', 'us'), ('ibus', 'voiceio')]"),
    ("[('ibus', 'anthy')]", "jp", "[('ibus', 'anthy'), ('ibus', 'voiceio')]"),
    # An empty list means the system's layout: it stays, and stays first.
    ("@a(ss) []", "de", "[('xkb', 'de'), ('ibus', 'voiceio')]"),
    ("@a(ss) []", "us+dvorak", "[('xkb', 'us+dvorak'), ('ibus', 'voiceio')]"),
    ("@a(ss) []", None, "[('xkb', 'us'), ('ibus', 'voiceio')]"),
])
def test_voiceio_is_added_after_the_users_own_sources(gnome, before, layout, after):
    gnome.update(sources=before, layout=layout)
    install.ensure_gnome_input_source()
    assert gnome["sources"] == after
    assert install.gnome_source_configured()


def test_unreadable_sources_are_left_alone(gnome):
    gnome["sources"] = "No such schema"
    install.ensure_gnome_input_source()
    assert gnome["sources"] == "No such schema"
    assert install.gnome_source_configured() is None


def test_a_layout_added_meanwhile_is_kept(gnome, monkeypatch):
    gnome["sources"] = "@a(ss) []"

    def slow_layout():
        gnome["sources"] = "[('xkb', 'fr')]"
        return "de"
    monkeypatch.setattr("voiceio.typers.keymap.system_layout", slow_layout)
    install.ensure_gnome_input_source()
    assert gnome["sources"] == "[('xkb', 'fr'), ('ibus', 'voiceio')]"


def test_without_gsettings_nothing_is_claimed(gnome, monkeypatch):
    def missing(cmd, **kw):
        raise FileNotFoundError(cmd[0])
    monkeypatch.setattr(install.subprocess, "run", missing)
    assert install.gnome_source_configured() is None


def test_a_refused_write_is_logged_not_called_added(gnome, monkeypatch, caplog):
    real = install.subprocess.run

    def refuse(cmd, **kw):
        return real(cmd, **kw) if cmd == GET else subprocess.CompletedProcess(cmd, 1, "", "read-only")
    monkeypatch.setattr(install.subprocess, "run", refuse)
    with caplog.at_level("INFO", logger="voiceio.ibus.install"):
        install.ensure_gnome_input_source()
    assert "read-only" in caplog.text and "Added" not in caplog.text


@pytest.mark.parametrize("is_gnome, shown", [(True, True), (False, False)])
def test_doctor_names_the_gnome_source_only_on_gnome(gnome, monkeypatch, is_gnome, shown):
    gnome["is_gnome"] = is_gnome
    monkeypatch.setattr("voiceio.ibus.ping_engine", lambda timeout: True)
    monkeypatch.setattr(install, "component_installed", lambda: True)
    monkeypatch.setattr(install, "daemon_running", lambda: True)
    status = health._check_ibus()
    assert status.gnome_source_configured is (False if is_gnome else None)
    report = MagicMock(ibus_checks=status, macos_app=None, whisper_device="", hotkey_backends=[],
                       typer_backends=[], tray_fix_hint="", tray_reason="")
    report.features = health.FeatureGroups()
    assert ("GNOME input source" in health.format_report(report)) is shown
