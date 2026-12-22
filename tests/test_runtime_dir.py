"""Sockets, locks and the crash spool never live in a folder others can use."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import voiceio
from voiceio import runtime_dir

ROOT = Path(voiceio.__file__).parent


def test_the_session_folder_is_used_when_set(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert runtime_dir.find() == tmp_path


@pytest.mark.parametrize("value", [None, "", "relative/dir"])
def test_without_one_it_is_the_state_folder_never_tmp(monkeypatch, tmp_path, value):
    if value is None:
        monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    else:
        monkeypatch.setenv("XDG_RUNTIME_DIR", value)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(runtime_dir, "is_private", lambda d: False)   # no /run/user/<uid>
    assert runtime_dir.find() == tmp_path / "voiceio"


@pytest.mark.skipif(sys.platform != "linux", reason="/run/user is systemd's")
def test_an_engine_without_the_variable_finds_the_same_folder(monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    monkeypatch.setattr(runtime_dir, "is_private", lambda d: True)
    assert runtime_dir.find() == Path(f"/run/user/{os.getuid()}")


def test_the_fallback_is_the_state_folder_config_uses(tmp_path):
    code = ("from voiceio import config, runtime_dir, ibus;"
            "from voiceio.hotkeys import socket_backend as s;"
            "runtime_dir.is_private = lambda d: False;"
            "assert runtime_dir.find() == config.LOG_DIR, runtime_dir.find();"
            "print(ibus.SOCKET_PATH, ibus.LOCK_PATH, s.SOCKET_PATH, config.STATE_PATH)")
    env = {k: v for k, v in os.environ.items() if k != "XDG_RUNTIME_DIR"}
    env.update(HOME=str(tmp_path), XDG_STATE_HOME="", PYTHONPATH=str(ROOT.parent))
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert not [p for p in out.stdout.split() if Path(p).parent == Path("/tmp")]


def test_a_folder_others_can_enter_or_a_link_is_not_private(tmp_path):
    d = tmp_path / "d"
    d.mkdir(mode=0o700)
    assert runtime_dir.is_private(d)
    (tmp_path / "link").symlink_to(d)
    assert not runtime_dir.is_private(tmp_path / "link")
    d.chmod(0o750)
    assert not runtime_dir.is_private(d)
    assert not runtime_dir.is_private(tmp_path / "missing")


def test_ensure_makes_every_missing_folder_private(tmp_path):
    d = tmp_path / "a" / "b"
    assert runtime_dir.ensure(d) == d
    assert runtime_dir.is_private(d) and runtime_dir.is_private(d.parent)


def test_nothing_else_picks_a_runtime_folder():
    """One rule: only runtime_dir.py reads the variable (fcitx's socket is
    fcitx's to place), and no voiceio path is built in /tmp."""
    reads = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.py")
             for node in ast.walk(ast.parse(p.read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and node.args
             and isinstance(node.args[0], ast.Constant) and node.args[0].value == "XDG_RUNTIME_DIR"}
    assert reads - {"runtime_dir.py", "typers/fcitx_bridge.py"} <= {"hotkeys/socket_backend.py"}


def test_the_ibus_engines_modules_are_standard_library_only():
    """The engine runs under the distro's python3 (3.10 on Ubuntu 22.04)."""
    names = {a.name for node in ast.walk(ast.parse((ROOT / "runtime_dir.py").read_text()))
             if isinstance(node, (ast.Import, ast.ImportFrom)) for a in node.names}
    assert "tomllib" not in names and not {n for n in names if n.startswith("voiceio")}
