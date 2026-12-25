"""A new Mac user, from the install to the first sentence: doctor, `voiceio
service` and setup say what is missing. Apple's calls are stood in for."""
from __future__ import annotations

import argparse
import subprocess
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from test_setup import _LINUX_CHECKS, _patch_noninteractive, cfg_paths  # noqa: F401
from voiceio import feedback, health, macos_launcher, service
from voiceio.backends import ProbeResult
from voiceio.cli import servicecmd
from voiceio.hotkeys import socket_backend
from voiceio.hotkeys.pynput_backend import MACOS_PERMISSION_HINT, NO_ACCESSIBILITY
from voiceio.macos_launcher import LauncherStatus, Permission
from voiceio.setup import noninteractive, steps

_microphone_refused = macos_launcher.microphone_refused      # conftest replaces it
_MAC_CHECKS = dict(_LINUX_CHECKS, is_mac=True, is_linux=False, display="darwin", pynput=True)


def _app(accessibility=True, listen=True, microphone=True) -> LauncherStatus:
    return LauncherStatus(permissions=[Permission("Accessibility", accessibility),
                                       Permission("Input Monitoring", listen),
                                       Permission("Microphone", microphone)])


# ── doctor ───────────────────────────────────────────────────────────────

@pytest.fixture
def doctor(monkeypatch, macos):
    """check_health on a Mac: the terminal's Accessibility and the app's status."""
    def run(terminal: bool, app: LauncherStatus | None, reason: str = NO_ACCESSIBILITY):
        probe = ProbeResult(ok=True) if terminal else ProbeResult(
            ok=False, reason=reason, fix_hint=MACOS_PERMISSION_HINT)
        monkeypatch.setattr(health.hotkey_chain, "resolve", lambda p: [("pynput", MagicMock(), probe)])
        monkeypatch.setattr(health.typer_chain, "resolve", lambda p: [("pynput", MagicMock(), probe)])
        monkeypatch.setattr(macos_launcher, "status", lambda: app)
        report = health.check_health(macos)
        report.audio_ok = True      # not what these tests are about
        return report
    return run


def test_doctor_is_content_with_a_working_app_in_a_terminal_without_permissions(doctor):
    report = doctor(terminal=False, app=_app())
    assert report.all_ok
    assert NO_ACCESSIBILITY not in health.format_report(report)


def test_doctor_does_not_take_the_terminals_permission_for_the_apps(doctor):
    report = doctor(terminal=True, app=_app(listen=False))
    assert not report.all_ok
    assert not report.hotkey_backends[0].ok and "Input Monitoring" in report.hotkey_backends[0].reason
    assert report.typer_backends[0].ok      # typing needs Accessibility only


def test_doctor_judges_the_terminal_while_there_is_no_service(doctor):
    report = doctor(terminal=False, app=None)
    assert not report.all_ok and report.hotkey_backends[0].reason == NO_ACCESSIBILITY


def test_doctor_still_reports_a_missing_pynput(doctor):
    report = doctor(terminal=False, app=_app(), reason="pynput package not installed")
    assert not report.all_ok and report.hotkey_backends[0].reason == "pynput package not installed"


def test_a_public_report_names_neither_programs_nor_keys(doctor, monkeypatch):
    from voiceio import report
    from voiceio.config import Config, ModelConfig
    monkeypatch.setattr("voiceio.typers.macos_keys.keyboard_taken_by", lambda: "1Password")
    monkeypatch.setattr("voiceio.config.load", lambda: SimpleNamespace(
        hotkey=SimpleNamespace(key="cmd+k", backend="auto"), model=ModelConfig(name="small")))
    health = doctor(True, _app())
    assert any("1Password" in w for w in health.warnings)
    text = report.build_report(health, cfg=Config()).lower()
    assert "1password" not in text and "cmd+k" not in text and "command+k" not in text
    assert "a program keeps the keyboard to itself" in text and "shortcut can't work" in text


@pytest.mark.parametrize("key, known", [("ctrl+shift+!", False), ("ctrl+alt+d", True), ("f5", True)])
def test_setup_refuses_a_character_without_a_key_of_its_own(monkeypatch, key, known):
    monkeypatch.setattr("voiceio.hotkeys.combo.is_mac", lambda: True)
    monkeypatch.setattr("voiceio.typers.macos_keys.key_code", {"d": 2}.get)
    assert (steps._missing_on_this_mac(key) == "") == known


@pytest.mark.parametrize("program, said", [
    ("Terminal", "Terminal keeps the keyboard"), ("", "Another program keeps the keyboard"), (None, "")])
def test_doctor_names_the_program_that_protects_the_keyboard(doctor, monkeypatch, program, said):
    monkeypatch.setattr("voiceio.typers.macos_keys.keyboard_taken_by", lambda: program)
    out = health.format_report(doctor(terminal=True, app=_app()))
    assert ("Secure Keyboard Entry" in out) is (program is not None) and said in out


# ── a refused microphone ─────────────────────────────────────────────────

@pytest.mark.parametrize("status, refused", [(0, False), (1, True), (2, True), (3, False)])
def test_a_refused_microphone_is_not_called_muted(monkeypatch, status, refused):
    monkeypatch.setattr("sys.platform", "darwin")
    monkeypatch.setattr(macos_launcher, "microphone_status", lambda: status)
    monkeypatch.setattr(macos_launcher, "microphone_refused", _microphone_refused)
    said = []
    monkeypatch.setattr(feedback, "notify", lambda title, body, **k: said.append(f"{title} {body}"))
    feedback.mic_alert("VoiceIO: no sound", "Nothing was heard.")
    assert ("Privacy & Security → Microphone" in said[0]) is refused
    assert ("muted" in said[0]) is not refused


def test_an_unanswered_microphone_question_keeps_the_usual_words(monkeypatch):
    monkeypatch.setattr("sys.platform", "darwin")

    def fail():
        raise OSError("no such framework")
    monkeypatch.setattr(macos_launcher, "microphone_status", fail)
    assert _microphone_refused() is False


# ── voiceio service start / restart ──────────────────────────────────────

@pytest.fixture
def launchd(monkeypatch, tmp_path):
    """The agent's states as launchd reports them, and the daemon's socket."""
    world = SimpleNamespace(states=["running"], socket=tmp_path / "voiceio.sock", app=_app(), now=0.0)

    def state(*_):
        return world.states.pop(0) if len(world.states) > 1 else world.states[0]

    def start():
        if world.states[-1] == "running":
            world.socket.touch()
        return True

    def sleep(secs):
        world.now += secs
    monkeypatch.setattr(service, "_IS_MAC", True)
    monkeypatch.setattr(service, "is_installed", lambda: True)
    monkeypatch.setattr(service, "_launch_agent_state", state)
    monkeypatch.setattr(service, "start_service", start)
    monkeypatch.setattr(service, "restart_service", start)
    monkeypatch.setattr(socket_backend, "SOCKET_PATH", world.socket)
    monkeypatch.setattr(macos_launcher, "status", lambda: world.app)
    monkeypatch.setattr("time.sleep", sleep)
    monkeypatch.setattr("time.monotonic", lambda: world.now)
    return world


def _service(action: str) -> int:
    try:
        servicecmd._cmd_service(argparse.Namespace(action=action, now=True))
    except SystemExit as e:
        return e.code
    return 0


@pytest.mark.parametrize("action", ["start", "restart"])
def test_a_service_that_stays_up_is_reported_as_before(launchd, capsys, action):
    assert _service(action) == 0
    assert capsys.readouterr().out == f"Service {action}ed.\n"


@pytest.mark.parametrize("action", ["start", "restart"])
def test_a_service_that_stops_for_want_of_a_permission_says_which(launchd, capsys, action):
    launchd.states, launchd.app = ["running", "running", "not running"], _app(accessibility=False)
    launchd.socket.touch()      # left by a daemon that crashed
    launchd.states.insert(0, "not running")
    assert _service(action) == 1
    out = capsys.readouterr().out
    assert "stopped right after it started" in out and f"Service {action}ed" not in out
    assert "✗ Accessibility" in out and "Input Monitoring" not in out


def test_a_service_that_stops_with_every_permission_points_at_the_log(launchd, capsys):
    launchd.states = ["not running"]
    assert _service("restart") == 1
    assert "launchd.log" in capsys.readouterr().out


def test_a_service_that_runs_without_the_microphone_still_says_so(launchd, capsys):
    launchd.app = _app(microphone=False)
    assert _service("restart") == 0
    out = capsys.readouterr().out
    assert "Service restarted." in out and "✗ Microphone" in out


def test_stopping_the_service_leaves_a_daemon_in_a_terminal_its_socket(launchd, monkeypatch):
    launchd.states = ["not running"]
    launchd.socket.touch()
    monkeypatch.setattr("voiceio.pidlock.daemon_alive", lambda path: True)
    servicecmd._forget_old_socket()
    assert launchd.socket.exists()
    monkeypatch.setattr("voiceio.pidlock.daemon_alive", lambda path: False)
    servicecmd._forget_old_socket()
    assert not launchd.socket.exists()


@pytest.mark.parametrize("action", ["start", "restart"])
def test_the_service_is_not_started_beside_a_daemon_in_a_terminal(launchd, monkeypatch, capsys, action):
    launchd.states = ["not running"]
    launchd.socket.touch()
    monkeypatch.setattr("voiceio.pidlock.daemon_alive", lambda path: True)
    monkeypatch.setattr(service, f"{action}_service", lambda: pytest.fail("started"))
    assert _service(action) == 1
    assert "already runs in a terminal" in capsys.readouterr().err


def test_a_service_that_stops_at_the_last_moment_did_not_start(launchd, monkeypatch):
    monkeypatch.setattr(service, "restart_service", lambda: True)
    monkeypatch.setattr(service, "_launch_agent_state",
                        lambda *_: "running" if launchd.now < 29.5 else "not running")
    assert _service("restart") == 1


def test_a_service_still_loading_its_model_counts_as_started(launchd, monkeypatch):
    monkeypatch.setattr(service, "restart_service", lambda: True)       # no socket yet
    assert _service("restart") == 0 and launchd.now >= 30


# ── a folder that is not on PATH ─────────────────────────────────────────

@pytest.mark.parametrize("on_path", [True, False])
def test_setup_puts_an_installed_voiceio_on_path(monkeypatch, tmp_path, capsys, on_path):
    """uv from Homebrew leaves ~/.local/bin off PATH: the command was there,
    so setup said "voiceio in PATH" and left it."""
    home, env_bin = tmp_path / "home", tmp_path / "env" / "bin"
    local = home / ".local" / "bin"
    for folder in (local, env_bin):
        folder.mkdir(parents=True)
    (env_bin / "voiceio").write_text("#!/bin/sh\n")
    (env_bin / "voiceio").chmod(0o755)
    (local / "voiceio").symlink_to(env_bin / "voiceio")
    monkeypatch.setattr(service, "LOCAL_BIN", local)
    monkeypatch.setattr(service, "_PATH_HINT_ADDED", False)
    monkeypatch.setattr(service.Path, "home", lambda: home)
    monkeypatch.setattr("sys.prefix", str(tmp_path / "env"))
    monkeypatch.setenv("SHELL", "/bin/zsh")
    monkeypatch.setenv("PATH", str(local) if on_path else "/usr/bin:/bin")
    steps._ensure_cli_commands()
    assert (home / ".zshrc").exists() is not on_path
    assert ("Restart your terminal" in capsys.readouterr().out) is not on_path
    assert steps._voiceio() == ("voiceio" if on_path else "~/.local/bin/voiceio")


# ── setup without Apple's Command Line Tools ─────────────────────────────

@pytest.fixture
def no_tools(monkeypatch):
    monkeypatch.setattr(macos_launcher, "lacks_tools", lambda: True)
    monkeypatch.setattr(service, "install_service", lambda: False)


@pytest.mark.parametrize("yes", [True, False])
def test_setup_offers_apples_installer_at_the_start(no_tools, monkeypatch, capsys, yes):
    ran = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **k: ran.append(argv))
    monkeypatch.setattr(steps, "_ask_yn", lambda *a, **k: yes)
    steps._offer_mac_tools()
    assert ran == ([["xcode-select", "--install"]] if yes else [])
    out = capsys.readouterr().out
    assert "Command Line Tools" in out and ("Click Install" in out if yes else "later" in out)


def test_setup_does_not_mention_tools_that_are_there(monkeypatch, capsys):
    monkeypatch.setattr(macos_launcher, "lacks_tools", lambda: False)
    steps._offer_mac_tools()
    assert capsys.readouterr().out == ""


def test_an_app_that_is_built_needs_no_tools(monkeypatch):
    monkeypatch.setattr(macos_launcher, "_compiler", lambda: None)
    monkeypatch.setattr(macos_launcher, "is_current", lambda: True)
    assert not macos_launcher.lacks_tools()
    monkeypatch.setattr(macos_launcher, "is_current", lambda: False)
    assert macos_launcher.lacks_tools()


def _finish_setup(monkeypatch) -> steps.SetupState:
    state = steps.SetupState(checks=dict(_MAC_CHECKS), hotkey="ctrl+alt+v")
    for name in ("_refuse_ephemeral_env", "_preflight_deps", "_step_system_check", "_step_language",
                 "_step_model", "_step_hotkey", "_step_extras"):
        monkeypatch.setattr(steps, name, lambda *a, **k: None)
    monkeypatch.setattr(steps, "_welcome", lambda: state)
    monkeypatch.setattr(steps, "_step_finalize", steps._install_autostart)
    monkeypatch.setattr("voiceio.selftest.after_setup",
                        lambda **kw: SimpleNamespace(model_loaded=True, failed=None))
    steps.run_wizard()
    return state


def test_setup_without_the_tools_ends_with_the_two_commands(no_tools, monkeypatch, capsys):
    _finish_setup(monkeypatch)
    out = capsys.readouterr().out
    assert "You're ready" not in out and "Almost there" in out
    assert out.index("xcode-select --install") < out.rindex("voiceio service install")


def test_setup_whose_service_could_not_be_installed_is_not_ready(monkeypatch, capsys):
    monkeypatch.setattr(macos_launcher, "lacks_tools", lambda: False)
    monkeypatch.setattr(service, "install_service", lambda: False)
    _finish_setup(monkeypatch)
    out = capsys.readouterr().out
    assert "You're ready" not in out and "voiceio service install" in out


def test_setup_defaults_without_the_tools_fails_and_says_why(
        cfg_paths, no_tools, monkeypatch, capsys):  # noqa: F811
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: dict(_MAC_CHECKS))
    assert noninteractive.run_setup_noninteractive({}) == 8
    out = capsys.readouterr().out
    assert out.index("step=tools status=missing") < out.index("step=model")
    assert "xcode-select --install, then voiceio service install" in out and "step=done" not in out
    assert cfg_paths.exists()       # the rest of setup is done


def test_setup_defaults_says_what_is_left_to_allow(cfg_paths, monkeypatch, capsys):  # noqa: F811
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: dict(_MAC_CHECKS))
    monkeypatch.setattr(service, "install_service", lambda: True)
    monkeypatch.setattr(macos_launcher, "lacks_tools", lambda: False)
    monkeypatch.setattr(macos_launcher, "status", lambda: _app(accessibility=False))
    monkeypatch.setattr(macos_launcher, "ask_permissions", lambda st: None)
    assert noninteractive.run_setup_noninteractive({}) == 0
    done = capsys.readouterr().out.splitlines()[-1]
    assert "step=done status=ok" in done and "then voiceio service restart" in done


def test_setup_defaults_without_a_service_needs_no_tools(
        cfg_paths, no_tools, monkeypatch, capsys):  # noqa: F811
    _patch_noninteractive(monkeypatch)
    monkeypatch.setattr(noninteractive, "_check_system", lambda: dict(_MAC_CHECKS))
    assert noninteractive.run_setup_noninteractive({"install_service": False}) == 0
    assert "step=tools" not in capsys.readouterr().out
