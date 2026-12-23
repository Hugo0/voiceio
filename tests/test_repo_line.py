"""The one quiet repository line at the end of `voiceio doctor` and setup."""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest
from test_report import _doctor, doctor_env, identity  # noqa: F401 (fixtures)

from voiceio.config import REPO_URL

PKG = Path(__file__).resolve().parents[1] / "voiceio"


@pytest.fixture
def terminal(monkeypatch, capsys):
    monkeypatch.delenv("VOICEIO_NO_HINTS", raising=False)
    monkeypatch.setattr("voiceio.telemetry.offer", lambda: None)
    monkeypatch.setattr("voiceio.report._interactive", lambda: False)

    def set_tty(on: bool):
        monkeypatch.setattr(sys.stdout, "isatty", lambda: on, raising=False)
    return set_tty


def _setup(monkeypatch, capsys, *argv):
    from voiceio import cli
    monkeypatch.setattr("voiceio.setup.run_wizard", lambda: print("WIZARD"))
    monkeypatch.setattr("voiceio.setup.run_setup_noninteractive",
                        lambda *a, **k: print("NONINTERACTIVE") or 0)
    monkeypatch.setattr("voiceio.report.offer_after_setup", lambda: None)
    monkeypatch.setattr(sys, "argv", ["voiceio", "setup", *argv])
    try:
        cli.main()
    except SystemExit as e:
        assert not e.code, f"voiceio setup {argv} exited with {e.code}"
    out = capsys.readouterr().out
    assert ("NONINTERACTIVE" if argv else "WIZARD") in out, "setup did not run"
    return out


@pytest.mark.parametrize("run, argv", [(_doctor, ()), (_doctor, ("--fix",)), (_setup, ())])
def test_last_line_on_a_terminal_is_the_repository(monkeypatch, capsys, doctor_env, terminal, run, argv):  # noqa: F811
    terminal(True)
    out = run(monkeypatch, capsys, *argv)
    assert out.count(REPO_URL) == 1
    assert REPO_URL in out.rstrip().splitlines()[-1]


@pytest.mark.parametrize("run, argv", [(_doctor, ()), (_doctor, ("--fix",)), (_setup, ())])
def test_no_line_when_stdout_is_not_a_terminal(monkeypatch, capsys, doctor_env, terminal, run, argv):  # noqa: F811
    terminal(False)
    assert REPO_URL not in run(monkeypatch, capsys, *argv)


def test_no_line_for_an_agent_setup_or_when_hints_are_silenced(monkeypatch, capsys, doctor_env, terminal):  # noqa: F811
    terminal(True)
    assert REPO_URL not in _setup(monkeypatch, capsys, "--defaults")
    assert REPO_URL not in _setup(monkeypatch, capsys, "--answers", '{"retain_audio": false}')
    monkeypatch.setenv("VOICEIO_NO_HINTS", "1")
    assert REPO_URL not in _doctor(monkeypatch, capsys)


def test_only_doctor_and_setup_print_it():
    """Never the daemon, a notification or any other command."""
    calls = set()
    for path in PKG.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "print_repo_line" not in text:
            continue
        for fn in ast.walk(ast.parse(text)):
            if isinstance(fn, ast.FunctionDef) and any(
                    isinstance(n, ast.Call) and "print_repo_line" in ast.unparse(n.func) for n in ast.walk(fn)):
                calls.add((str(path.relative_to(PKG)), fn.name))
    assert calls == {("cli/doctor.py", "_cmd_doctor"), ("cli/__init__.py", "_cmd_setup")}
